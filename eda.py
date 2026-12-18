from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import ttest_ind

DATA_FILE = Path("data/books_dataset.csv")
REPORT_DIR = Path("reports")
RATING_MAP = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5,
              "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}


def main():
    if not DATA_FILE.exists():
        raise SystemExit(f"Dataset not found: {DATA_FILE}. Put books_dataset.csv in the data folder.")

    df = pd.read_csv(DATA_FILE)
    required = {"title", "price_gbp", "rating"}
    missing_columns = required - set(df.columns)
    if missing_columns:
        raise SystemExit(f"Missing required columns: {', '.join(sorted(missing_columns))}")

    df["price_gbp"] = pd.to_numeric(df["price_gbp"], errors="coerce")
    df["rating_numeric"] = df["rating"].astype(str).str.strip().map(RATING_MAP)

    total_rows = len(df)
    missing_by_column = df.isna().sum()
    duplicate_rows = int(df.duplicated().sum())
    valid_prices = df["price_gbp"].dropna()

    q1 = valid_prices.quantile(0.25) if len(valid_prices) else np.nan
    q3 = valid_prices.quantile(0.75) if len(valid_prices) else np.nan
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = df[df["price_gbp"].lt(lower_bound) | df["price_gbp"].gt(upper_bound)] if len(valid_prices) else df.iloc[0:0]

    low_rated = df.loc[df["rating_numeric"].isin([1, 2]), "price_gbp"].dropna()
    high_rated = df.loc[df["rating_numeric"].isin([4, 5]), "price_gbp"].dropna()
    if len(low_rated) >= 2 and len(high_rated) >= 2:
        test = ttest_ind(low_rated, high_rated, equal_var=False, nan_policy="omit")
        test_result = (
            f"Welch t-test comparing mean price (1–2 stars vs 4–5 stars): "
            f"t={test.statistic:.3f}, p-value={test.pvalue:.4f}. "
            "Interpret cautiously; this is an observational dataset."
        )
    else:
        test_result = (
            "Welch t-test not run: each rating group needs at least two valid prices. "
            "Use a larger dataset for this hypothesis check."
        )

    rating_counts = df["rating_numeric"].value_counts(dropna=False).sort_index()
    report = [
        "EXPLORATORY DATA ANALYSIS REPORT",
        "=" * 38,
        f"Rows: {total_rows}",
        f"Columns: {len(df.columns)}",
        f"Duplicate rows: {duplicate_rows}",
        "",
        "DATA TYPES",
        str(df.dtypes),
        "",
        "MISSING VALUES",
        str(missing_by_column),
        "",
        "PRICE SUMMARY (GBP)",
        str(df["price_gbp"].describe()),
        "",
        "RATING COUNTS (1 to 5 stars; NaN means unrecognized/missing)",
        str(rating_counts),
        "",
        "POTENTIAL PRICE OUTLIERS (IQR RULE)",
        f"Lower bound: {lower_bound:.2f}" if pd.notna(lower_bound) else "Lower bound: unavailable",
        f"Upper bound: {upper_bound:.2f}" if pd.notna(upper_bound) else "Upper bound: unavailable",
        f"Potential outlier rows: {len(outliers)}",
        str(outliers[["title", "price_gbp", "rating"]].to_string(index=False)) if len(outliers) else "None detected",
        "",
        "HYPOTHESIS CHECK",
        "H0: mean prices are equal for lower-rated (1–2 stars) and higher-rated (4–5 stars) books.",
        test_result,
        "",
        "DATA QUALITY NOTES",
        "- Check missing prices and unrecognized ratings before drawing conclusions.",
        "- Duplicate detection above checks complete duplicate rows.",
        "- IQR flags unusual values for review; it does not prove a value is incorrect.",
    ]

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "eda_report.txt").write_text("\n".join(report), encoding="utf-8")
    df.to_csv(REPORT_DIR / "books_cleaned.csv", index=False, encoding="utf-8-sig")

    print("\n".join(report))
    print(f"\nSaved report: {(REPORT_DIR / 'eda_report.txt').resolve()}")
    print(f"Saved cleaned dataset: {(REPORT_DIR / 'books_cleaned.csv').resolve()}")


if __name__ == "__main__":
    main()
