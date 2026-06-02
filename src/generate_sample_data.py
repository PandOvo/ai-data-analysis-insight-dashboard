from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


REGIONS = ["华东", "华南", "华北", "华中", "西南", "西北", "东北"]
PROVINCES = {
    "华东": ["上海", "江苏", "浙江", "山东", "安徽"],
    "华南": ["广东", "福建", "广西", "海南"],
    "华北": ["北京", "天津", "河北", "山西"],
    "华中": ["湖北", "湖南", "河南", "江西"],
    "西南": ["四川", "重庆", "云南", "贵州"],
    "西北": ["陕西", "甘肃", "宁夏", "新疆"],
    "东北": ["辽宁", "吉林", "黑龙江"],
}
CATEGORIES = ["数码配件", "家居生活", "个护美妆", "食品饮料", "运动户外", "母婴亲子"]
CHANNELS = ["自然流量", "内容种草", "直播间", "搜索广告", "社群私域", "会员推荐"]
MEMBER_LEVELS = ["普通", "银卡", "金卡", "黑金"]
CAMPAIGNS = {
    "2025-06-18": "618",
    "2025-11-11": "双11",
    "2026-03-08": "女神节",
    "2026-05-20": "520",
}


def random_dates(rng: np.random.Generator, start: str, end: str, size: int) -> pd.DatetimeIndex:
    start_ts = pd.Timestamp(start).value // 10**9
    end_ts = pd.Timestamp(end).value // 10**9
    return pd.to_datetime(rng.integers(start_ts, end_ts, size=size), unit="s").normalize()


def build_customers(rng: np.random.Generator, n_customers: int = 1200) -> pd.DataFrame:
    regions = rng.choice(REGIONS, size=n_customers, p=[0.27, 0.21, 0.16, 0.12, 0.11, 0.07, 0.06])
    provinces = [rng.choice(PROVINCES[region]) for region in regions]
    signup_dates = random_dates(rng, "2024-08-01", "2026-05-15", n_customers)
    level_probs = [0.58, 0.25, 0.13, 0.04]

    return pd.DataFrame(
        {
            "customer_id": [f"C{idx:05d}" for idx in range(1, n_customers + 1)],
            "signup_date": signup_dates,
            "region": regions,
            "province": provinces,
            "age_group": rng.choice(["18-24", "25-34", "35-44", "45-54", "55+"], size=n_customers, p=[0.14, 0.36, 0.28, 0.16, 0.06]),
            "acquisition_channel": rng.choice(CHANNELS, size=n_customers, p=[0.22, 0.2, 0.18, 0.17, 0.15, 0.08]),
            "member_level": rng.choice(MEMBER_LEVELS, size=n_customers, p=level_probs),
        }
    )


def choose_order_date(rng: np.random.Generator, n_orders: int) -> tuple[pd.DatetimeIndex, list[str]]:
    base_dates = random_dates(rng, "2025-01-01", "2026-05-31", n_orders)
    campaign_ids = ["常规"] * n_orders

    campaign_mask = rng.random(n_orders) < 0.16
    campaign_keys = list(CAMPAIGNS.keys())
    chosen_campaigns = rng.choice(campaign_keys, size=campaign_mask.sum(), p=[0.28, 0.36, 0.18, 0.18])
    campaign_dates = []
    for date_text in chosen_campaigns:
        offset = int(rng.integers(-3, 4))
        campaign_dates.append(pd.Timestamp(str(date_text)) + pd.Timedelta(days=offset))
    base_dates = pd.Series(base_dates)
    base_dates.loc[campaign_mask] = campaign_dates
    for idx, date_text in zip(np.where(campaign_mask)[0], chosen_campaigns):
        campaign_ids[idx] = CAMPAIGNS[date_text]

    return pd.DatetimeIndex(base_dates), campaign_ids


def build_orders(customers: pd.DataFrame, rng: np.random.Generator, n_orders: int = 8500) -> pd.DataFrame:
    level_weight = customers["member_level"].map({"普通": 1.0, "银卡": 1.8, "金卡": 2.7, "黑金": 4.2}).to_numpy()
    channel_weight = customers["acquisition_channel"].map({"会员推荐": 1.5, "社群私域": 1.35}).fillna(1.0).to_numpy()
    probs = level_weight * channel_weight
    probs = probs / probs.sum()

    customer_idx = rng.choice(customers.index, size=n_orders, p=probs)
    selected = customers.loc[customer_idx].reset_index(drop=True)
    order_dates, campaign_ids = choose_order_date(rng, n_orders)

    category_base_price = {
        "数码配件": 180,
        "家居生活": 130,
        "个护美妆": 95,
        "食品饮料": 65,
        "运动户外": 230,
        "母婴亲子": 150,
    }
    categories = rng.choice(CATEGORIES, size=n_orders, p=[0.2, 0.18, 0.21, 0.22, 0.1, 0.09])
    unit_prices = np.array([category_base_price[item] for item in categories]) * rng.lognormal(mean=0.0, sigma=0.28, size=n_orders)
    quantities = np.maximum(1, rng.poisson(lam=1.25, size=n_orders))
    discount = rng.choice([0, 0.05, 0.08, 0.12, 0.2, 0.3], size=n_orders, p=[0.42, 0.18, 0.14, 0.12, 0.1, 0.04])
    campaign_boost = pd.Series(campaign_ids).ne("常规").to_numpy()
    discount[campaign_boost] = np.maximum(discount[campaign_boost], rng.choice([0.12, 0.2, 0.3], campaign_boost.sum(), p=[0.45, 0.4, 0.15]))

    orders = pd.DataFrame(
        {
            "order_id": [f"O{idx:07d}" for idx in range(1, n_orders + 1)],
            "customer_id": selected["customer_id"],
            "order_date": order_dates,
            "region": selected["region"],
            "province": selected["province"],
            "product_category": categories,
            "quantity": quantities,
            "unit_price": unit_prices.round(2),
            "discount_rate": discount,
            "payment_status": rng.choice(["paid", "failed"], size=n_orders, p=[0.965, 0.035]),
            "order_status": rng.choice(["completed", "cancelled"], size=n_orders, p=[0.97, 0.03]),
            "refund_flag": rng.choice([0, 1], size=n_orders, p=[0.975, 0.025]),
            "campaign_id": campaign_ids,
        }
    )

    missing_region = rng.choice(orders.index, size=25, replace=False)
    missing_category = rng.choice(orders.index, size=20, replace=False)
    invalid_quantity = rng.choice(orders.index, size=12, replace=False)
    zero_price = rng.choice(orders.index, size=8, replace=False)
    orders.loc[missing_region, "region"] = np.nan
    orders.loc[missing_category, "product_category"] = np.nan
    orders.loc[invalid_quantity, "quantity"] = -1
    orders.loc[zero_price, "unit_price"] = 0

    duplicated = orders.sample(45, random_state=7)
    return pd.concat([orders, duplicated], ignore_index=True)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    customers = build_customers(rng)
    orders = build_orders(customers, rng)
    customers.to_csv(RAW_DIR / "customers.csv", index=False, encoding="utf-8-sig")
    orders.to_csv(RAW_DIR / "orders.csv", index=False, encoding="utf-8-sig")
    print(f"Generated {len(customers):,} customers and {len(orders):,} raw order rows.")


if __name__ == "__main__":
    main()
