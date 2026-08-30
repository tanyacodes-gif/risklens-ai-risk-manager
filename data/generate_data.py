"""
Generates a synthetic e-commerce order dataset for the Return-Risk Scorer.

Each row = one order. Label = whether the order was eventually returned.
The signal is intentionally noisy/realistic (not perfectly separable) so
that the resulting precision/recall numbers are honest, not a cherry-picked
demo number.

Run:
    python generate_data.py --n 6000 --seed 42 --out transactions.csv
"""

import argparse
import numpy as np
import pandas as pd

CATEGORIES = [
    "Apparel", "Footwear", "Electronics", "Beauty", "Home & Kitchen",
    "Mobile Accessories", "Furniture", "Toys", "Books", "Sports",
]

# Base return-rate priors per category (India e-commerce ballpark, illustrative)
CATEGORY_RETURN_PRIOR = {
    "Apparel": 0.22,
    "Footwear": 0.18,
    "Electronics": 0.07,
    "Beauty": 0.05,
    "Home & Kitchen": 0.08,
    "Mobile Accessories": 0.06,
    "Furniture": 0.10,
    "Toys": 0.06,
    "Books": 0.02,
    "Sports": 0.07,
}

PAYMENT_METHODS = ["COD", "UPI", "Card", "NetBanking", "Wallet"]
# COD orders are known to have materially higher return rates
PAYMENT_RETURN_MULT = {"COD": 1.9, "UPI": 0.8, "Card": 0.75, "NetBanking": 0.85, "Wallet": 0.9}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def generate(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    category = rng.choice(CATEGORIES, size=n)
    payment_method = rng.choice(PAYMENT_METHODS, size=n, p=[0.38, 0.30, 0.20, 0.07, 0.05])

    order_value = np.round(np.exp(rng.normal(6.5, 0.9, size=n)), 2)  # skewed, ~ INR 300-15000
    order_value = np.clip(order_value, 99, 60000)

    discount_pct = np.clip(rng.normal(15, 12, size=n), 0, 80)
    is_flash_sale = rng.binomial(1, 0.18, size=n)

    customer_age_days = np.clip(rng.exponential(400, size=n), 1, 3000).astype(int)
    is_new_customer = (customer_age_days < 30).astype(int)

    customer_past_orders = np.clip(rng.poisson(customer_age_days / 90 + 0.5), 0, 200)
    customer_past_return_rate = np.clip(
        rng.beta(2, 10, size=n) + 0.15 * (payment_method == "COD"), 0, 1
    )

    size_variant_product = rng.binomial(1, 0.5, size=n)  # apparel/footwear-style sizing risk
    size_variant_product = np.where(
        np.isin(category, ["Apparel", "Footwear"]), rng.binomial(1, 0.85, size=n), size_variant_product
    )

    delivery_days = np.clip(rng.normal(4.5, 2.2, size=n), 1, 20).round().astype(int)
    delivery_delay_flag = (delivery_days > 7).astype(int)

    reviews_checked = rng.binomial(1, 0.55, size=n)
    product_rating = np.clip(rng.normal(4.0, 0.6, size=n), 1, 5)
    num_product_reviews = np.clip(rng.exponential(120, size=n), 0, 5000).astype(int)

    price_vs_category_median = rng.normal(0, 1, size=n)  # z-score, higher = pricier than usual

    # ---- Build latent risk score (logit space) ----
    base_prior = np.array([CATEGORY_RETURN_PRIOR[c] for c in category])
    base_logit = np.log(base_prior / (1 - base_prior))

    pay_mult = np.array([PAYMENT_RETURN_MULT[p] for p in payment_method])

    logit = base_logit.copy()
    logit += np.log(pay_mult)                                   # payment method effect
    logit += 0.55 * size_variant_product                        # sizing risk (apparel/footwear)
    logit += 0.9 * customer_past_return_rate                    # repeat-returner signal
    logit += 0.35 * is_new_customer                              # new customers less predictable
    logit += 0.30 * is_flash_sale                                # impulse buys under flash sales
    logit += 0.02 * (discount_pct - 15) / 10                    # heavy discount -> mild uplift
    logit += 0.25 * delivery_delay_flag                          # late delivery frustration
    logit -= 0.20 * reviews_checked                              # checked reviews -> lower risk
    logit -= 0.12 * (product_rating - 4.0)                       # higher rated -> lower risk
    logit += 0.10 * np.clip(price_vs_category_median, -2, 2)     # pricier-than-usual -> mild uplift
    logit -= 0.08 * np.log1p(customer_past_orders)                # loyal/experienced buyer -> lower risk
    logit -= 0.15 * np.log1p(num_product_reviews) / 5             # well-reviewed product -> lower risk

    # irreducible noise so it's not perfectly separable
    logit += rng.normal(0, 0.6, size=n)

    p_return = sigmoid(logit)
    is_returned = rng.binomial(1, p_return)

    df = pd.DataFrame({
        "order_id": [f"ORD{100000+i}" for i in range(n)],
        "category": category,
        "payment_method": payment_method,
        "order_value_inr": order_value,
        "discount_pct": np.round(discount_pct, 1),
        "is_flash_sale": is_flash_sale,
        "customer_account_age_days": customer_age_days,
        "is_new_customer": is_new_customer,
        "customer_past_orders": customer_past_orders,
        "customer_past_return_rate": np.round(customer_past_return_rate, 3),
        "size_variant_product": size_variant_product,
        "delivery_days": delivery_days,
        "delivery_delay_flag": delivery_delay_flag,
        "reviews_checked_before_purchase": reviews_checked,
        "product_rating": np.round(product_rating, 2),
        "num_product_reviews": num_product_reviews,
        "price_vs_category_median_z": np.round(price_vs_category_median, 3),
        "is_returned": is_returned,
    })
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="transactions.csv")
    args = ap.parse_args()

    df = generate(args.n, args.seed)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")
    print(f"Overall return rate: {df['is_returned'].mean():.3f}")
    print(df.groupby("category")["is_returned"].mean().sort_values(ascending=False))
