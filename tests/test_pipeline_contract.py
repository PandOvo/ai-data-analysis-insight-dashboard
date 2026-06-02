from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
REPORT = ROOT / "reports" / "ai_business_report.md"


def test_generated_kpi_summary_has_required_metrics() -> None:
    summary = json.loads((PROCESSED / "kpi_summary.json").read_text(encoding="utf-8"))
    assert summary["total_revenue"] > 0
    assert summary["total_orders"] > 0
    assert 0 <= summary["repurchase_rate"] <= 1
    assert 0 <= summary["churn_rate"] <= 1


def test_customer_segments_and_anomalies_exist() -> None:
    rfm = pd.read_csv(PROCESSED / "rfm_segments.csv")
    anomalies = pd.read_csv(PROCESSED / "anomalies.csv")
    assert "高价值客户" in set(rfm["rfm_segment"])
    assert anomalies["is_anomaly"].astype(str).isin(["True", "False"]).all()
    assert anomalies["is_anomaly"].astype(str).eq("True").sum() > 0


def test_report_contains_business_recommendations() -> None:
    report = REPORT.read_text(encoding="utf-8")
    assert "执行摘要" in report
    assert "运营建议" in report
    assert "流失" in report

