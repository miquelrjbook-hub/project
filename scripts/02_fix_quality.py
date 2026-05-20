#!/usr/bin/env python3
"""Fix remaining data quality issues in the cleaned IT support dataset."""
import sys
from pathlib import Path
import pandas as pd

def main():
    base = Path(__file__).resolve().parent.parent
    clean_dir = base / "data" / "cleaned"

    # Files
    dim_customer_path = clean_dir / "dim_customer.csv"
    fact_tickets_path = clean_dir / "fact_tickets.csv"
    tickets_enriched_path = clean_dir / "tickets_enriched.csv"

    if not dim_customer_path.exists():
        sys.exit(f"Missing {dim_customer_path}")
    if not fact_tickets_path.exists():
        sys.exit(f"Missing {fact_tickets_path}")
    if not tickets_enriched_path.exists():
        sys.exit(f"Missing {tickets_enriched_path}")

    # 1. Deduplicate dim_customer
    dim_cust = pd.read_csv(dim_customer_path)
    dup_ids = dim_cust[dim_cust.duplicated(subset="customer_id", keep=False)]
    if not dup_ids.empty:
        dups = dup_ids["customer_id"].unique()
        dim_cust = dim_cust.drop_duplicates(subset="customer_id", keep="first")
        print(f"Removed {len(dups)} duplicate customer rows for customer_id(s): {list(dups)}")
    else:
        print("No duplicate customers found.")

    # 2. Load fact_tickets and tickets_enriched
    fact = pd.read_csv(fact_tickets_path)
    enriched = pd.read_csv(tickets_enriched_path)

    # 3. Add csat_response flag
    fact["csat_response"] = (fact["csat_score"] > 0).astype(int)
    enriched["csat_response"] = (enriched["csat_score"] > 0).astype(int)
    responded = fact["csat_response"].sum()
    total = len(fact)
    print(f"Added csat_response column — {responded} surveys responded ({responded/total*100:.1f}%), {total-responded} no response ({(total-responded)/total*100:.1f}%)")

    # 4. Impute missing region using customer country
    country_region_map = {
        'germany': 'EU', 'austria': 'EU', 'switzerland': 'EU',
        'france': 'EU', 'italy': 'EU', 'spain': 'EU', 'netherlands': 'EU',
        'belgium': 'EU', 'sweden': 'EU', 'poland': 'EU',
        'brazil': 'LATAM', 'argentina': 'LATAM', 'chile': 'LATAM',
        'mexico': 'LATAM', 'colombia': 'LATAM',
        'india': 'APAC', 'japan': 'APAC', 'china': 'APAC',
        'singapore': 'APAC', 'australia': 'APAC', 'south korea': 'APAC',
        'uae': 'MEA', 'united arab emirates': 'MEA', 'saudi arabia': 'MEA',
        'south africa': 'MEA', 'egypt': 'MEA',
        'usa': 'NA', 'united states': 'NA', 'canada': 'NA',
        'united kingdom': 'EU', 'uk': 'EU'
    }

    # Merge customer country from dim_cust (use cleaned version)
    cust_country = dim_cust[["customer_id", "country"]].drop_duplicates(subset="customer_id")
    fact = fact.merge(cust_country, on="customer_id", how="left")
    missing_region = fact["region"].isna() | (fact["region"].astype(str).str.lower().isin(["nan", "unknown", ""]))
    fact["country_lower"] = fact["country"].astype(str).str.lower()
    mapped_region = fact["country_lower"].map(country_region_map)
    fact.loc[missing_region & mapped_region.notna(), "region"] = mapped_region
    fact.loc[missing_region & mapped_region.isna(), "region"] = "Unknown"
    imputed = missing_region.sum()
    still_unknown = (fact["region"] == "Unknown").sum() - ( (fact["region"] == "Unknown") & ~missing_region ).sum()  # simplified
    # Actually count imputed vs unknown
    after_impute = fact["region"].isna().sum()
    print(f"Imputed {imputed - after_impute} missing regions from country. {after_impute} left as Unknown (or still NaN).")
    # Drop helper columns
    fact = fact.drop(columns=["country", "country_lower"], errors="ignore")

    # 5. Apply same region fix to enriched
    enriched = enriched.merge(cust_country, on="customer_id", how="left")
    missing_enriched = enriched["region"].isna() | (enriched["region"].astype(str).str.lower().isin(["nan", "unknown", ""]))
    enriched["country_lower"] = enriched["country"].astype(str).str.lower()
    mapped_enriched = enriched["country_lower"].map(country_region_map)
    enriched.loc[missing_enriched & mapped_enriched.notna(), "region"] = mapped_enriched
    enriched.loc[missing_enriched & mapped_enriched.isna(), "region"] = "Unknown"
    enriched = enriched.drop(columns=["country", "country_lower"], errors="ignore")

    # 6. Fill missing resolution_summary for resolved/closed_no_action
    fill_cond = (enriched["status"].isin(["resolved", "closed_no_action"])) & (enriched["resolution_summary"].isna() | (enriched["resolution_summary"].astype(str).str.strip() == ""))
    filled = fill_cond.sum()
    enriched.loc[fill_cond, "resolution_summary"] = "No summary provided"
    print(f"Filled {filled} missing resolution_summary entries for resolved/closed tickets.")

    # 7. Save all
    dim_cust.to_csv(dim_customer_path, index=False)
    fact.to_csv(fact_tickets_path, index=False)
    enriched.to_csv(tickets_enriched_path, index=False)

    print("\n=== Data Quality Fixes Complete ===")
    print(f"Duplicate customers removed: {len(dup_ids) if not dup_ids.empty else 0}")
    print(f"Missing regions imputed: {imputed - after_impute}")
    print(f"Missing regions left as Unknown: {after_impute}")
    print(f"CSAT response flags added: {responded} responses, {total-responded} no response")
    print(f"Resolution summary gaps filled: {filled}")

if __name__ == "__main__":
    main()
