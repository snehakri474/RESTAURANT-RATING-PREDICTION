"""Phase 5B: Association Rules & Market Basket Analysis.

Implements:
- Transaction basket encoding using mlxtend.preprocessing.TransactionEncoder
- Frequent itemset mining using Apriori (mlxtend.frequent_patterns.apriori)
- Association rule generation (Support, Confidence, Lift)
- Both cross-attribute restaurant rules and pure multi-cuisine combinations
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

from src.config import CLEANED_DATA_PATH, OUTPUTS_DIR


def _price_tier(cost: float) -> str:
    if cost <= 300:
        return "Price: Budget (<=300)"
    if cost <= 700:
        return "Price: Mid-Range (301-700)"
    return "Price: Premium (>700)"


def build_restaurant_baskets(df: pd.DataFrame, top_n_cuisines: int = 25) -> tuple[list[list[str]], list[list[str]]]:
    """Create (1) full attribute baskets and (2) multi-cuisine baskets per restaurant."""
    # Identify top individual cuisines to keep basket item space clean and meaningful
    all_cuisines = (
        df["cuisines_raw"]
        .dropna()
        .str.split(",")
        .explode()
        .str.strip()
    )
    top_cuisines = set(all_cuisines.value_counts().head(top_n_cuisines).index)

    full_baskets: list[list[str]] = []
    cuisine_baskets: list[list[str]] = []

    for _, row in df.iterrows():
        cuisines = [
            c.strip()
            for c in str(row["cuisines_raw"]).split(",")
            if c.strip() in top_cuisines
        ]
        # Deduplicate cuisines within one restaurant
        cuisines = sorted(set(cuisines))
        if len(cuisines) >= 2:
            cuisine_baskets.append(cuisines)

        basket = [f"Cuisine: {c}" for c in cuisines]
        basket.append(f"Type: {row['primary_rest_type']}")
        basket.append(f"Rating: {row['rating_category']}")
        basket.append(_price_tier(float(row["approx_cost"])))
        basket.append(
            "Online Delivery: Yes" if int(row["online_order_bin"]) == 1 else "Online Delivery: No"
        )
        if int(row["book_table_bin"]) == 1:
            basket.append("Table Booking: Yes")

        full_baskets.append(sorted(set(basket)))

    return full_baskets, cuisine_baskets


def mine_rules(
    baskets: list[list[str]],
    min_support: float,
    min_confidence: float,
    min_lift: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Encode baskets and mine frequent itemsets and association rules with mlxtend."""
    te = TransactionEncoder()
    encoded_array = te.fit(baskets).transform(baskets)
    basket_df = pd.DataFrame(encoded_array, columns=te.columns_)

    frequent_itemsets = apriori(
        basket_df,
        min_support=min_support,
        use_colnames=True,
        max_len=3,
    )
    if frequent_itemsets.empty:
        return frequent_itemsets, pd.DataFrame()

    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence,
    )
    rules = rules[rules["lift"] >= min_lift].copy()

    # Format frozensets as readable comma-separated strings
    frequent_out = frequent_itemsets.copy()
    frequent_out["itemsets_str"] = frequent_out["itemsets"].apply(
        lambda s: ", ".join(sorted(s))
    )
    frequent_out["length"] = frequent_out["itemsets"].apply(len)
    frequent_out = frequent_out[["itemsets_str", "length", "support"]].sort_values(
        by="support", ascending=False
    )
    frequent_out["support"] = frequent_out["support"].round(4)

    if rules.empty:
        return frequent_out, pd.DataFrame()

    rules["antecedents"] = rules["antecedents"].apply(lambda s: ", ".join(sorted(s)))
    rules["consequents"] = rules["consequents"].apply(lambda s: ", ".join(sorted(s)))
    cols = ["antecedents", "consequents", "support", "confidence", "lift", "conviction"]
    rules_out = rules[cols].sort_values(by=["lift", "confidence"], ascending=False).reset_index(drop=True)
    for col in ["support", "confidence", "lift", "conviction"]:
        rules_out[col] = rules_out[col].round(4)

    return frequent_out, rules_out


def run_association_rules_pipeline() -> dict[str, Any]:
    """Execute Phase 5B Market Basket Analysis and save discovered patterns."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PHASE 5B: ASSOCIATION RULES & MARKET BASKET ANALYSIS")
    print("=" * 70)

    df = pd.read_csv(CLEANED_DATA_PATH)
    full_baskets, cuisine_baskets = build_restaurant_baskets(df)

    freq_all, rules_all = mine_rules(
        full_baskets,
        min_support=0.04,
        min_confidence=0.45,
        min_lift=1.15,
    )
    freq_cuisines, rules_cuisines = mine_rules(
        cuisine_baskets,
        min_support=0.03,
        min_confidence=0.35,
        min_lift=1.10,
    )

    freq_all.to_csv(OUTPUTS_DIR / "frequent_itemsets.csv", index=False)
    rules_all.to_csv(OUTPUTS_DIR / "association_rules.csv", index=False)

    cuisine_pairs = freq_cuisines[freq_cuisines["length"] >= 2].reset_index(drop=True)
    cuisine_pairs.to_csv(OUTPUTS_DIR / "cuisine_combinations.csv", index=False)
    rules_cuisines.to_csv(OUTPUTS_DIR / "cuisine_association_rules.csv", index=False)

    print(f"Total restaurant baskets analyzed : {len(full_baskets)}")
    print(f"Multi-cuisine baskets analyzed    : {len(cuisine_baskets)}")
    print(f"Frequent itemsets found           : {len(freq_all)}")
    print(f"Cross-attribute rules found       : {len(rules_all)}")
    print(f"Frequent cuisine combinations     : {len(cuisine_pairs)}")

    print("\nTop 10 Frequent Multi-Cuisine Combinations:")
    print(cuisine_pairs.head(10).to_string(index=False))
    print("\nTop 10 Association Rules (by Lift):")
    print(rules_all.head(10).to_string(index=False))

    return {
        "frequent_itemsets": freq_all,
        "rules_all": rules_all,
        "cuisine_pairs": cuisine_pairs,
        "rules_cuisines": rules_cuisines,
    }


if __name__ == "__main__":
    run_association_rules_pipeline()
