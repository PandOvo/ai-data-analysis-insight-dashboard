from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.insight_generator import make_dashboard_insights


ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_PATH = ROOT / "reports" / "ai_business_report.md"


st.set_page_config(
    page_title="AI 经营数据分析与智能洞察看板",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    orders = pd.read_csv(PROCESSED_DIR / "clean_orders.csv", parse_dates=["order_date"])
    customers = pd.read_csv(PROCESSED_DIR / "customer_features.csv", parse_dates=["last_order_date"])
    monthly = pd.read_csv(PROCESSED_DIR / "monthly_metrics.csv")
    regional = pd.read_csv(PROCESSED_DIR / "regional_metrics.csv")
    anomalies = pd.read_csv(PROCESSED_DIR / "anomalies.csv", parse_dates=["order_date"])
    return orders, customers, monthly, regional, anomalies


def metric_card(label: str, value: str, help_text: str | None = None) -> None:
    st.metric(label=label, value=value, help=help_text)


def currency(value: float) -> str:
    return f"¥{value:,.0f}"


def pct(value: float) -> str:
    return f"{value:.1%}"


def main() -> None:
    if not (PROCESSED_DIR / "clean_orders.csv").exists():
        st.error("未找到分析产物，请先运行：python -m src.generate_sample_data && python -m src.pipeline")
        st.stop()

    orders, customers, monthly, regional, anomalies = load_data()

    st.title("AI 经营数据分析与智能洞察看板")

    min_date = orders["order_date"].min().date()
    max_date = orders["order_date"].max().date()
    with st.sidebar:
        st.header("筛选")
        date_range = st.date_input("日期范围", value=(min_date, max_date), min_value=min_date, max_value=max_date)
        regions = st.multiselect("地区", sorted(orders["region"].unique()), default=sorted(orders["region"].unique()))
        categories = st.multiselect(
            "品类",
            sorted(orders["product_category"].unique()),
            default=sorted(orders["product_category"].unique()),
        )
        segments = st.multiselect(
            "客户分层",
            sorted(customers["rfm_segment"].unique()),
            default=sorted(customers["rfm_segment"].unique()),
        )

    start_date, end_date = date_range if isinstance(date_range, tuple) else (min_date, max_date)
    filtered_orders = orders[
        (orders["order_date"].dt.date >= start_date)
        & (orders["order_date"].dt.date <= end_date)
        & (orders["region"].isin(regions))
        & (orders["product_category"].isin(categories))
    ]
    filtered_customers = customers[customers["rfm_segment"].isin(segments)]
    filtered_orders = filtered_orders[filtered_orders["customer_id"].isin(filtered_customers["customer_id"])]

    revenue = filtered_orders["net_revenue"].sum()
    orders_count = filtered_orders["order_id"].nunique()
    customer_count = filtered_orders["customer_id"].nunique()
    aov = revenue / orders_count if orders_count else 0
    repurchase_rate = (
        filtered_orders.groupby("customer_id")["order_id"].nunique().ge(2).mean()
        if customer_count
        else 0
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        metric_card("成交收入", currency(revenue))
    with c2:
        metric_card("有效订单", f"{orders_count:,}")
    with c3:
        metric_card("有效客户", f"{customer_count:,}")
    with c4:
        metric_card("客单价", currency(aov))
    with c5:
        metric_card("复购率", pct(repurchase_rate))

    overview_tab, customer_tab, anomaly_tab, insight_tab = st.tabs(["经营概览", "客户分层", "异常预警", "AI 洞察"])

    with overview_tab:
        left, right = st.columns([1.2, 1])
        daily = (
            filtered_orders.groupby("order_date", as_index=False)
            .agg(net_revenue=("net_revenue", "sum"), orders=("order_id", "nunique"))
            .sort_values("order_date")
        )
        with left:
            st.subheader("收入趋势")
            st.plotly_chart(
                px.line(daily, x="order_date", y="net_revenue", markers=True, labels={"net_revenue": "成交收入"}),
                use_container_width=True,
            )
        with right:
            st.subheader("品类收入贡献")
            category = (
                filtered_orders.groupby("product_category", as_index=False)["net_revenue"]
                .sum()
                .sort_values("net_revenue", ascending=False)
            )
            st.plotly_chart(
                px.bar(category, x="net_revenue", y="product_category", orientation="h", labels={"net_revenue": "成交收入"}),
                use_container_width=True,
            )

        st.subheader("地区差异")
        st.dataframe(regional.sort_values("revenue", ascending=False), use_container_width=True, hide_index=True)

    with customer_tab:
        left, right = st.columns([1, 1])
        segment_summary = (
            filtered_customers.groupby("rfm_segment", as_index=False)
            .agg(
                customers=("customer_id", "nunique"),
                revenue=("monetary", "sum"),
                avg_recency=("recency_days", "mean"),
                avg_frequency=("frequency", "mean"),
            )
            .sort_values("revenue", ascending=False)
        )
        with left:
            st.subheader("RFM 客户结构")
            st.plotly_chart(px.pie(segment_summary, names="rfm_segment", values="customers"), use_container_width=True)
        with right:
            st.subheader("客户价值贡献")
            st.plotly_chart(
                px.bar(segment_summary, x="rfm_segment", y="revenue", labels={"revenue": "成交收入"}),
                use_container_width=True,
            )
        st.dataframe(segment_summary, use_container_width=True, hide_index=True)

    with anomaly_tab:
        st.subheader("异常交易日")
        anomaly_view = anomalies[anomalies["is_anomaly"] == True].sort_values("anomaly_score", ascending=False)
        st.dataframe(
            anomaly_view[["order_date", "revenue", "orders", "aov", "anomaly_score", "reason"]],
            use_container_width=True,
            hide_index=True,
        )
        st.plotly_chart(
            px.scatter(
                anomalies,
                x="order_date",
                y="revenue",
                size="orders",
                color="is_anomaly",
                labels={"revenue": "成交收入"},
            ),
            use_container_width=True,
        )

    with insight_tab:
        st.subheader("自动经营洞察")
        for item in make_dashboard_insights(filtered_orders, filtered_customers):
            st.info(item)
        if REPORT_PATH.exists():
            st.markdown(REPORT_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

