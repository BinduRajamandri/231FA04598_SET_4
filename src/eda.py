from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.preprocess import TARGET_COLUMN


def run_eda(data_path: Path, evidence_dir: Path) -> dict:
    data = pd.read_csv(data_path)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    target_counts = data[TARGET_COLUMN].value_counts(dropna=False)
    invalid_rating = data["historical_customer_rating"].notna() & ~data[
        "historical_customer_rating"
    ].between(1, 5)
    invalid_values = {
        "negative_actual_delivery_days": int((data["actual_delivery_days"] < 0).sum()),
        "rating_outside_1_to_5": int(invalid_rating.sum()),
        "discount_exceeds_original_price": int(
            (data["discount_amount_inr"] > data["original_price_inr"]).sum()
        ),
        "previous_returns_exceed_previous_orders": int(
            (data["previous_returns"] > data["previous_orders"]).sum()
        ),
    }
    outlier_counts = {}
    for column in data.select_dtypes(include="number").columns:
        lower_quartile = data[column].quantile(0.25)
        upper_quartile = data[column].quantile(0.75)
        interquartile_range = upper_quartile - lower_quartile
        lower_bound = lower_quartile - 1.5 * interquartile_range
        upper_bound = upper_quartile + 1.5 * interquartile_range
        outlier_counts[column] = int(
            ((data[column] < lower_bound) | (data[column] > upper_bound)).sum()
        )
    report = [
        "E-Commerce Product Return Dataset: EDA Summary",
        f"Shape: {data.shape[0]} rows x {data.shape[1]} columns",
        f"Duplicate rows: {int(data.duplicated().sum())}",
        f"Duplicate order IDs: {int(data['order_id'].duplicated().sum())}",
        "",
        "Column data types:",
        data.dtypes.to_string(),
        "",
        "Missing values by column:",
        data.isna().sum().to_string(),
        "",
        "Numeric summary:",
        data.describe(include="number").round(3).to_string(),
        "",
        "Class distribution:",
        target_counts.to_string(),
        "",
        "Numeric outlier counts by 1.5 x IQR rule:",
        "\n".join(f"{name}: {count}" for name, count in outlier_counts.items()),
        "",
        "Invalid value counts (not including missing values):",
        "\n".join(f"{name}: {count}" for name, count in invalid_values.items()),
        "",
        "Engineering notes: discount_percentage, delivery_delay_days, and",
        "customer_return_frequency are derived from fields available at order time.",
    ]
    (evidence_dir / "eda_summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    data.describe(include="all").transpose().to_csv(evidence_dir / "descriptive_statistics.csv")

    fig, axis = plt.subplots(figsize=(7, 4))
    sns.countplot(data=data, x=TARGET_COLUMN, order=target_counts.index, ax=axis, color="#2b7a78")
    axis.set(title="Product Return Class Distribution", xlabel="Return status", ylabel="Orders")
    fig.tight_layout()
    fig.savefig(evidence_dir / "class_distribution.png", dpi=150)
    plt.close(fig)

    numeric = data.select_dtypes(include="number")
    fig, axis = plt.subplots(figsize=(9, 7))
    sns.heatmap(numeric.corr(), cmap="vlag", center=0, annot=True, fmt=".2f", ax=axis)
    axis.set_title("Numeric Feature Correlations")
    fig.tight_layout()
    fig.savefig(evidence_dir / "numeric_correlations.png", dpi=150)
    plt.close(fig)
    return {"shape": data.shape, "class_distribution": target_counts.to_dict(), "invalid_values": invalid_values}


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    run_eda(project_root / "data" / "ecommerce_returns.csv", project_root / "evidence")