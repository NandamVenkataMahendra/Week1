"""
Expense Data Cleaning & Exploratory Analysis
Run: python expense_analysis.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
INPUT_FILE = ROOT / "expenses.csv"
CLEAN_FILE = ROOT / "clean.csv"
TOTALS_FILE = ROOT / "category_totals.csv"
CHART_FILE = ROOT / "category_expenses.png"

REQUIRED_COLUMNS = ["expense_id", "date", "category", "amount", "description"]

def clean_expenses(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, standardize and clean expense records."""
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    cleaned = df[REQUIRED_COLUMNS].copy()
    cleaned = cleaned.drop_duplicates()

    # Normalize text fields and convert empty strings to missing values.
    for col in ["expense_id", "category", "description"]:
        cleaned[col] = cleaned[col].astype("string").str.strip()
        cleaned[col] = cleaned[col].replace("", pd.NA)

    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")
    cleaned["amount"] = pd.to_numeric(cleaned["amount"], errors="coerce")

    # Records without a usable date or expense ID cannot be reliably tracked.
    cleaned = cleaned.dropna(subset=["expense_id", "date"])

    # Negative expenses are invalid for this simple expense-tracking dataset.
    cleaned = cleaned[cleaned["amount"].isna() | (cleaned["amount"] >= 0)].copy()

    cleaned["category"] = cleaned["category"].fillna("Uncategorized")
    cleaned["description"] = cleaned["description"].fillna("No description")

    # Impute missing amounts using the median of the corresponding category.
    category_medians = cleaned.groupby("category")["amount"].transform("median")
    overall_median = cleaned["amount"].median()
    if pd.isna(overall_median):
        overall_median = 0.0
    cleaned["amount"] = cleaned["amount"].fillna(category_medians).fillna(overall_median)

    cleaned["amount"] = cleaned["amount"].astype(float).round(2)
    cleaned["date"] = cleaned["date"].dt.strftime("%Y-%m-%d")
    cleaned = cleaned.sort_values(["date", "expense_id"]).reset_index(drop=True)
    return cleaned

def analyze_expenses(cleaned: pd.DataFrame) -> pd.DataFrame:
    """Return category-wise totals in descending order."""
    if cleaned.empty:
        return pd.DataFrame(columns=["category", "total_expense"])
    totals = (cleaned.groupby("category", as_index=False)["amount"]
              .sum()
              .rename(columns={"amount": "total_expense"})
              .sort_values("total_expense", ascending=False))
    totals["total_expense"] = totals["total_expense"].round(2)
    return totals.reset_index(drop=True)

def create_chart(totals: pd.DataFrame, output_path=CHART_FILE) -> None:
    """Create a labelled category-wise expense bar chart."""
    fig, ax = plt.subplots(figsize=(9, 5))
    if totals.empty:
        ax.text(0.5, 0.5, "No expense data available", ha="center", va="center")
        ax.set_axis_off()
    else:
        bars = ax.bar(totals["category"], totals["total_expense"])
        ax.set_title("Category-wise Expense Summary")
        ax.set_xlabel("Expense Category")
        ax.set_ylabel("Total Expense")
        ax.tick_params(axis="x", rotation=25)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")
    original = pd.read_csv(INPUT_FILE)
    cleaned = clean_expenses(original)
    totals = analyze_expenses(cleaned)
    cleaned.to_csv(CLEAN_FILE, index=False)
    totals.to_csv(TOTALS_FILE, index=False)
    create_chart(totals)
    print(f"Original records: {len(original)}")
    print(f"Cleaned records: {len(cleaned)}")
    print(f"Records removed: {len(original) - len(cleaned)}")
    print("\nCategory-wise totals:")
    print(totals.to_string(index=False))
    print(f"\nSaved: {CLEAN_FILE.name}, {TOTALS_FILE.name}, {CHART_FILE.name}")

if __name__ == "__main__":
    main()
