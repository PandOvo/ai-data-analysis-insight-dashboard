from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from src.insight_generator import build_report, write_report


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
WAREHOUSE_DIR = ROOT / "data" / "warehouse"
REPORTS_DIR = ROOT / "reports"


def _score_by_quantile(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    ranked = series.rank(method="first")
    score = pd.qcut(ranked, 5, labels=[1, 2, 3, 4, 5]).astype(int)
    return score if higher_is_better else 6 - score


def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    orders = pd.read_csv(RAW_DIR / "orders.csv")
    customers = pd.read_csv(RAW_DIR / "customers.csv")
    return orders, customers


def clean_orders(orders: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    orders = orders.copy()
    customers = customers.copy()

    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    customers["signup_date"] = pd.to_datetime(customers["signup_date"], errors="coerce")
    orders = orders.drop_duplicates(subset=["order_id"], keep="first")

    orders = orders.merge(
        customers[["customer_id", "region", "province", "acquisition_channel", "member_level"]],
        on="customer_id",
        how="left",
        suffixes=("", "_customer"),
    )
    orders["region"] = orders["region"].fillna(orders["region_customer"]).fillna("未知")
    orders["province"] = orders["province"].fillna(orders["province_customer"]).fillna("未知")
    orders["product_category"] = orders["product_category"].fillna("未分类")
    orders["campaign_id"] = orders["campaign_id"].fillna("常规")

    numeric_cols = ["quantity", "unit_price", "discount_rate"]
    for col in numeric_cols:
        orders[col] = pd.to_numeric(orders[col], errors="coerce")

    valid = (
        orders["order_date"].notna()
        & orders["customer_id"].notna()
        & orders["quantity"].gt(0)
        & orders["unit_price"].gt(0)
        & orders["discount_rate"].between(0, 0.9)
        & orders["payment_status"].eq("paid")
        & orders["order_status"].eq("completed")
        & orders["refund_flag"].eq(0)
    )
    orders = orders.loc[valid].copy()
    orders["gross_revenue"] = orders["quantity"] * orders["unit_price"]
    orders["net_revenue"] = orders["gross_revenue"] * (1 - orders["discount_rate"])
    orders["order_month"] = orders["order_date"].dt.to_period("M").astype(str)
    return orders[
        [
            "order_id",
            "customer_id",
            "order_date",
            "order_month",
            "region",
            "province",
            "product_category",
            "quantity",
            "unit_price",
            "discount_rate",
            "gross_revenue",
            "net_revenue",
            "campaign_id",
            "acquisition_channel",
            "member_level",
        ]
    ]


def build_customer_features(cleaned: pd.DataFrame) -> pd.DataFrame:
    analysis_date = cleaned["order_date"].max() + pd.Timedelta(days=1)
    features = (
        cleaned.groupby("customer_id")
        .agg(
            last_order_date=("order_date", "max"),
            first_order_date=("order_date", "min"),
            frequency=("order_id", "nunique"),
            monetary=("net_revenue", "sum"),
            avg_order_value=("net_revenue", "mean"),
            region=("region", lambda x: x.mode().iat[0]),
            member_level=("member_level", lambda x: x.mode().iat[0]),
            acquisition_channel=("acquisition_channel", lambda x: x.mode().iat[0]),
        )
        .reset_index()
    )
    features["recency_days"] = (analysis_date - features["last_order_date"]).dt.days
    features["recency_score"] = _score_by_quantile(features["recency_days"], higher_is_better=False)
    features["frequency_score"] = _score_by_quantile(features["frequency"], higher_is_better=True)
    features["monetary_score"] = _score_by_quantile(features["monetary"], higher_is_better=True)
    features["rfm_score"] = (
        features["recency_score"].astype(str)
        + features["frequency_score"].astype(str)
        + features["monetary_score"].astype(str)
    )

    def segment(row: pd.Series) -> str:
        if row["recency_score"] >= 4 and row["frequency_score"] >= 4 and row["monetary_score"] >= 4:
            return "高价值客户"
        if row["recency_score"] <= 2 and row["frequency_score"] >= 3 and row["monetary_score"] >= 3:
            return "流失预警客户"
        if row["recency_score"] >= 4 and row["frequency_score"] <= 2:
            return "新客观察"
        if row["monetary_score"] >= 4 and row["frequency_score"] <= 2:
            return "高客单潜力客户"
        if row["frequency_score"] >= 4:
            return "稳定复购客户"
        return "普通客户"

    features["rfm_segment"] = features.apply(segment, axis=1)
    features["churn_risk_score"] = (
        features["recency_days"].clip(0, 180) / 180 * 55
        + (5 - features["frequency_score"]) * 7
        + (5 - features["monetary_score"]) * 5
    ).round(1)
    features["is_churn_risk"] = features["churn_risk_score"].ge(60)

    cluster_input = features[["recency_days", "frequency", "monetary", "avg_order_value"]].copy()
    cluster_input["monetary"] = np.log1p(cluster_input["monetary"])
    cluster_input["avg_order_value"] = np.log1p(cluster_input["avg_order_value"])
    scaled = StandardScaler().fit_transform(cluster_input)
    features["behavior_cluster"] = KMeans(n_clusters=4, random_state=42, n_init="auto").fit_predict(scaled)
    return features


def build_sql_metrics(cleaned: pd.DataFrame, customer_features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    WAREHOUSE_DIR.mkdir(parents=True, exist_ok=True)
    db_path = WAREHOUSE_DIR / "business_metrics.db"
    with sqlite3.connect(db_path) as conn:
        cleaned.assign(order_date=cleaned["order_date"].dt.strftime("%Y-%m-%d")).to_sql("fact_orders", conn, if_exists="replace", index=False)
        customer_features.assign(
            last_order_date=customer_features["last_order_date"].dt.strftime("%Y-%m-%d"),
            first_order_date=customer_features["first_order_date"].dt.strftime("%Y-%m-%d"),
        ).to_sql("customer_features", conn, if_exists="replace", index=False)

        monthly_sql = """
        SELECT
            order_month AS month,
            SUM(net_revenue) AS revenue,
            COUNT(DISTINCT order_id) AS orders,
            COUNT(DISTINCT customer_id) AS customers,
            SUM(net_revenue) / COUNT(DISTINCT order_id) AS aov
        FROM fact_orders
        GROUP BY order_month
        ORDER BY order_month;
        """
        monthly = pd.read_sql_query(monthly_sql, conn)

        regional_sql = """
        SELECT
            o.region,
            SUM(o.net_revenue) AS revenue,
            COUNT(DISTINCT o.order_id) AS orders,
            COUNT(DISTINCT o.customer_id) AS customers,
            SUM(o.net_revenue) / COUNT(DISTINCT o.order_id) AS aov,
            AVG(CASE WHEN c.frequency >= 2 THEN 1.0 ELSE 0.0 END) AS repurchase_rate,
            AVG(CASE WHEN c.is_churn_risk = 1 THEN 1.0 ELSE 0.0 END) AS churn_risk_rate
        FROM fact_orders o
        JOIN customer_features c ON o.customer_id = c.customer_id
        GROUP BY o.region
        ORDER BY revenue DESC;
        """
        regional = pd.read_sql_query(regional_sql, conn)

        campaign_sql = """
        SELECT
            campaign_id,
            SUM(net_revenue) AS revenue,
            COUNT(DISTINCT order_id) AS orders,
            COUNT(DISTINCT customer_id) AS customers,
            SUM(net_revenue) / COUNT(DISTINCT order_id) AS aov
        FROM fact_orders
        GROUP BY campaign_id
        ORDER BY revenue DESC;
        """
        campaign = pd.read_sql_query(campaign_sql, conn)

    return monthly, regional, campaign


def build_rfm_summary(customer_features: pd.DataFrame) -> pd.DataFrame:
    return (
        customer_features.groupby("rfm_segment", as_index=False)
        .agg(
            customers=("customer_id", "nunique"),
            revenue=("monetary", "sum"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_order_value=("avg_order_value", "mean"),
            churn_risk_rate=("is_churn_risk", "mean"),
        )
        .sort_values("revenue", ascending=False)
    )


def detect_anomalies(cleaned: pd.DataFrame) -> pd.DataFrame:
    daily = (
        cleaned.groupby(cleaned["order_date"].dt.date)
        .agg(
            revenue=("net_revenue", "sum"),
            orders=("order_id", "nunique"),
            customers=("customer_id", "nunique"),
        )
        .reset_index()
        .rename(columns={"order_date": "order_date"})
    )
    daily["order_date"] = pd.to_datetime(daily["order_date"])
    daily["aov"] = daily["revenue"] / daily["orders"]
    features = daily[["revenue", "orders", "customers", "aov"]].fillna(0)
    model = IsolationForest(contamination=0.06, random_state=42)
    daily["is_anomaly"] = model.fit_predict(features) == -1
    daily["anomaly_score"] = (-model.score_samples(features)).round(4)
    rolling = daily["revenue"].rolling(window=14, min_periods=5).mean()
    daily["revenue_vs_rolling"] = ((daily["revenue"] - rolling) / rolling).fillna(0)

    def reason(row: pd.Series) -> str:
        if row["revenue_vs_rolling"] >= 0.45:
            return "收入显著高于近14日均值，可能由活动或大额订单拉动"
        if row["revenue_vs_rolling"] <= -0.35:
            return "收入显著低于近14日均值，需要排查流量、库存或支付链路"
        if row["aov"] > daily["aov"].quantile(0.9):
            return "客单价异常偏高，建议检查高价品类或大客户订单"
        return "多指标组合偏离常态"

    daily["reason"] = daily.apply(reason, axis=1)
    return daily.sort_values("order_date")


def build_summary(cleaned: pd.DataFrame, customer_features: pd.DataFrame) -> dict:
    total_revenue = float(cleaned["net_revenue"].sum())
    total_orders = int(cleaned["order_id"].nunique())
    total_customers = int(cleaned["customer_id"].nunique())
    repurchase_rate = float(customer_features["frequency"].ge(2).mean())
    churn_rate = float(customer_features["is_churn_risk"].mean())
    return {
        "total_revenue": total_revenue,
        "total_orders": total_orders,
        "total_customers": total_customers,
        "aov": total_revenue / total_orders if total_orders else 0,
        "repurchase_rate": repurchase_rate,
        "churn_rate": churn_rate,
        "high_value_customers": int((customer_features["rfm_segment"] == "高价值客户").sum()),
        "churn_risk_customers": int(customer_features["is_churn_risk"].sum()),
    }


def run_pipeline() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_orders, customers = load_raw_data()
    cleaned = clean_orders(raw_orders, customers)
    customer_features = build_customer_features(cleaned)
    monthly, regional, campaign = build_sql_metrics(cleaned, customer_features)
    rfm = build_rfm_summary(customer_features)
    anomalies = detect_anomalies(cleaned)
    summary = build_summary(cleaned, customer_features)
    report, llm_prompt = build_report(summary, monthly, regional, rfm, anomalies, campaign)

    cleaned.to_csv(PROCESSED_DIR / "clean_orders.csv", index=False, encoding="utf-8-sig")
    customer_features.to_csv(PROCESSED_DIR / "customer_features.csv", index=False, encoding="utf-8-sig")
    monthly.to_csv(PROCESSED_DIR / "monthly_metrics.csv", index=False, encoding="utf-8-sig")
    regional.to_csv(PROCESSED_DIR / "regional_metrics.csv", index=False, encoding="utf-8-sig")
    rfm.to_csv(PROCESSED_DIR / "rfm_segments.csv", index=False, encoding="utf-8-sig")
    anomalies.to_csv(PROCESSED_DIR / "anomalies.csv", index=False, encoding="utf-8-sig")
    campaign.to_csv(PROCESSED_DIR / "campaign_metrics.csv", index=False, encoding="utf-8-sig")
    (PROCESSED_DIR / "kpi_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(REPORTS_DIR / "ai_business_report.md", REPORTS_DIR / "llm_insight_prompt.md", report, llm_prompt)

    print("Pipeline finished.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI business analytics pipeline.")
    parser.parse_args()
    run_pipeline()


if __name__ == "__main__":
    main()

