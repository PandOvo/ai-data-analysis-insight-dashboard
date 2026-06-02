from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd


def _money(value: float) -> str:
    return f"¥{value:,.0f}"


def _pct(value: float) -> str:
    return f"{value:.1%}"


def make_dashboard_insights(orders: pd.DataFrame, customers: pd.DataFrame) -> list[str]:
    if orders.empty:
        return ["当前筛选条件下没有有效订单，建议放宽日期、地区或客群筛选。"]

    revenue = orders["net_revenue"].sum()
    order_count = orders["order_id"].nunique()
    customer_count = orders["customer_id"].nunique()
    aov = revenue / order_count if order_count else 0
    repurchase_rate = orders.groupby("customer_id")["order_id"].nunique().ge(2).mean() if customer_count else 0

    top_category = (
        orders.groupby("product_category")["net_revenue"].sum().sort_values(ascending=False).head(1)
    )
    top_region = orders.groupby("region")["net_revenue"].sum().sort_values(ascending=False).head(1)

    segment_share = customers["rfm_segment"].value_counts(normalize=True).head(1)
    top_segment = segment_share.index[0] if not segment_share.empty else "未分层客户"

    return [
        f"当前筛选范围贡献成交收入 {_money(revenue)}，有效订单 {order_count:,} 单，客单价 {_money(aov)}。",
        f"复购率为 {_pct(float(repurchase_rate))}，核心经营动作应围绕高价值客户留存和低频客户激活展开。",
        f"收入贡献最高的品类是 {top_category.index[0]}，最高地区是 {top_region.index[0]}，适合优先排查货品、库存和投放资源是否匹配。",
        f"当前占比最高的客户层级是 {top_segment}，建议结合会员权益、复购券和活动触达做差异化运营。",
    ]


def build_llm_prompt(summary: dict, highlights: Iterable[str]) -> str:
    payload = json.dumps(summary, ensure_ascii=False, indent=2)
    highlight_text = "\n".join(f"- {item}" for item in highlights)
    return f"""你是一名面向业务负责人的经营分析专家。请基于以下 KPI JSON 和关键事实，输出结构化经营洞察。

要求：
1. 先给 3 条执行摘要。
2. 再解释收入、复购、流失、地区差异和活动效果。
3. 每条建议必须能落地到运营动作。
4. 避免泛泛而谈，不要重复原始数据。

KPI JSON:
{payload}

关键事实:
{highlight_text}
"""


def build_report(
    summary: dict,
    monthly: pd.DataFrame,
    regional: pd.DataFrame,
    rfm: pd.DataFrame,
    anomalies: pd.DataFrame,
    campaign: pd.DataFrame,
) -> tuple[str, str]:
    top_month = monthly.sort_values("revenue", ascending=False).iloc[0]
    top_region = regional.sort_values("revenue", ascending=False).iloc[0]
    top_segment = rfm.sort_values("revenue", ascending=False).iloc[0]
    high_risk = rfm[rfm["rfm_segment"].str.contains("流失", na=False)]
    top_campaign = campaign.sort_values("revenue", ascending=False).iloc[0]
    top_anomalies = anomalies[anomalies["is_anomaly"] == True].sort_values("anomaly_score", ascending=False).head(5)

    highlights = [
        f"总成交收入 {_money(summary['total_revenue'])}，有效订单 {summary['total_orders']:,} 单。",
        f"整体复购率 {_pct(summary['repurchase_rate'])}，流失率 {_pct(summary['churn_rate'])}。",
        f"收入最高月份为 {top_month['month']}，收入 {_money(top_month['revenue'])}。",
        f"收入最高地区为 {top_region['region']}，收入 {_money(top_region['revenue'])}。",
        f"价值贡献最高客群为 {top_segment['rfm_segment']}，贡献收入 {_money(top_segment['revenue'])}。",
    ]

    anomaly_lines = []
    for _, row in top_anomalies.iterrows():
        anomaly_lines.append(
            f"- {pd.to_datetime(row['order_date']).date()}：收入 {_money(row['revenue'])}，订单 {int(row['orders'])} 单，原因：{row['reason']}"
        )
    if not anomaly_lines:
        anomaly_lines.append("- 未识别到显著异常交易日。")

    report = f"""# AI 经营数据分析与智能洞察报告

## 1. 执行摘要

- 本期总成交收入 {_money(summary['total_revenue'])}，有效订单 {summary['total_orders']:,} 单，有效客户 {summary['total_customers']:,} 人，客单价 {_money(summary['aov'])}。
- 复购率为 {_pct(summary['repurchase_rate'])}，流失率为 {_pct(summary['churn_rate'])}，说明经营重点需要同时覆盖高价值客户留存和低频客户激活。
- 收入最高地区是 {top_region['region']}，收入最高活动是 {top_campaign['campaign_id']}，活动期对收入峰值有明显拉动。

## 2. 指标体系

| 指标 | 结果 |
| --- | ---: |
| 总收入 | {_money(summary['total_revenue'])} |
| 有效订单 | {summary['total_orders']:,} |
| 有效客户 | {summary['total_customers']:,} |
| 客单价 | {_money(summary['aov'])} |
| 复购率 | {_pct(summary['repurchase_rate'])} |
| 流失率 | {_pct(summary['churn_rate'])} |

## 3. 客户分层洞察

- 价值贡献最高客群是 **{top_segment['rfm_segment']}**，贡献收入 {_money(top_segment['revenue'])}，应优先保障会员权益、客服响应和活动权益。
- 流失风险客群数量为 {int(high_risk['customers'].sum()) if not high_risk.empty else 0:,} 人，适合用召回券、私域触达和低门槛复购活动降低沉默周期。
- 高频但客单价偏低的客群适合做组合购、加价购和会员包邮门槛，提升单次交易价值。

## 4. 地区差异洞察

- {top_region['region']} 是收入贡献最高地区，收入 {_money(top_region['revenue'])}，复购率 {_pct(top_region['repurchase_rate'])}。
- 对低复购地区，应优先排查物流时效、售后体验、品类供给和投放渠道质量。
- 对高收入高复购地区，可以加大新品首发和会员专属活动，提升高价值客户粘性。

## 5. 异常检测结果

{chr(10).join(anomaly_lines)}

## 6. 活动效果

- 收入贡献最高活动是 **{top_campaign['campaign_id']}**，收入 {_money(top_campaign['revenue'])}，订单 {int(top_campaign['orders']):,} 单。
- 活动期需要区分“折扣拉动收入”和“真实复购提升”，避免只看 GMV 而忽略长期客户质量。
- 建议将活动复盘拆成拉新、复购、客单价和退款四类指标，判断活动是否真正改善经营效率。

## 7. 运营建议

- 对高价值客户：上线会员专属权益、提前购和专属客服，减少高客单客户流失。
- 对流失风险客户：按沉默天数分层召回，优先触达最近一次消费金额高、历史频次高的客户。
- 对地区运营：把高收入地区作为新品和活动试点，把低复购地区作为体验修复重点。
- 对周报日报：将异常交易日、客群结构变化和活动贡献自动写入固定模板，减少人工整理时间。
"""
    return report, build_llm_prompt(summary, highlights)


def write_report(report_path: Path, prompt_path: Path, report: str, prompt: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    prompt_path.write_text(prompt, encoding="utf-8")

