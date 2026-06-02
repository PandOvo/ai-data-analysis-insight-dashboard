# AI 经营数据分析与智能洞察看板

项目二：AI 数据分析自动化与智能洞察看板。

这个项目不是普通 Tableau 仪表盘，而是一套从业务数据到经营结论的自动化分析链路：数据清洗、口径统一、指标体系、RFM 分层、复购/流失分析、地区差异分析、异常检测、看板展示和 AI 经营洞察报告生成。

## 项目报告产出

**AI 经营数据分析与智能洞察看板 | AI 数据分析项目**

基于订单/客户行为数据搭建经营指标体系，完成数据清洗、口径统一、RFM 分层、复购/流失分析、地区差异分析和高价值客户识别。

引入 AI 洞察生成模块，将指标异常、客群变化和运营建议自动转化为结构化分析结论，减少人工撰写日报和周报成本。

搭建可视化看板，展示收入贡献、客户分层、复购率、流失预警和活动效果，并输出面向业务方的优化建议。

## 业务场景

样例数据采用电商订单与客户行为数据，覆盖：

- 订单收入、客单价、订单量、有效客户数
- RFM 客户分层和高价值客户识别
- 复购率、流失风险、低频高客单客户
- 地区收入贡献和地区差异
- 活动效果和异常交易日识别
- 面向业务方的自动经营洞察报告

## 看板预览

![AI 经营数据分析与智能洞察看板](reports/dashboard_screenshot.png)

## 技术栈

- Python
- SQL / SQLite
- pandas / numpy
- scikit-learn
- Streamlit
- AI insight generator

## 项目结构

```text
.
├── app.py
├── requirements.txt
├── sql/
│   └── business_metrics.sql
├── src/
│   ├── generate_sample_data.py
│   ├── insight_generator.py
│   └── pipeline.py
├── data/
│   ├── raw/
│   ├── processed/
│   └── warehouse/
├── reports/
└── tests/
```

## 快速运行

```bash
pip install -r requirements.txt
python -m src.generate_sample_data
python -m src.pipeline
streamlit run app.py
```

运行管道后会生成：

- `data/processed/clean_orders.csv`
- `data/processed/customer_features.csv`
- `data/processed/monthly_metrics.csv`
- `data/processed/regional_metrics.csv`
- `data/processed/rfm_segments.csv`
- `data/processed/anomalies.csv`
- `data/processed/campaign_metrics.csv`
- `data/processed/kpi_summary.json`
- `reports/ai_business_report.md`
- `reports/llm_insight_prompt.md`

## 核心方法

1. 数据清洗：去重、剔除无效订单、统一日期和地区口径、计算实际成交收入。
2. 指标体系：收入、订单量、有效客户、客单价、复购率、流失率、活动贡献。
3. 客户分层：基于 Recency、Frequency、Monetary 构建 RFM 评分和客户分层。
4. 异常检测：使用 Isolation Forest 识别收入、订单量、客单价异常交易日。
5. 智能洞察：将 KPI 变化、客群结构、地区差异和异常点转成结构化经营建议。
6. 看板展示：用 Streamlit 展示经营概览、客户分层、异常预警和 AI 洞察报告。

## 适合放进简历的表述

**AI 经营数据分析与智能洞察看板 | AI 数据分析项目**

基于订单/客户行为数据搭建经营指标体系，完成数据清洗、口径统一、RFM 分层、复购/流失分析、地区差异分析和高价值客户识别。引入 AI 洞察生成模块，将指标异常、客群变化和运营建议自动转化为结构化分析结论，减少人工撰写日报和周报成本。搭建可视化看板，展示收入贡献、客户分层、复购率、流失预警和活动效果，并输出面向业务方的优化建议。
