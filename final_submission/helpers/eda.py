"""Exploratory tables and figures for the adult Census-Income data."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.stats.contingency import association
from .features import NUMERIC_COLUMNS, MONEY_COLUMNS
from .evaluation import show_and_save


def plot_numeric_distributions(df, figures_dir):
    """Input: cleaned EDA frame and figure directory. Return: None; display and save the figure."""
    numeric_cols = NUMERIC_COLUMNS
    skewed_cols = set(MONEY_COLUMNS)
    classes = sorted(df["income_class"].dropna().unique())
    skewed_cols = {"wage_per_hour", "capital_gains", "capital_losses", "dividends_from_stocks"}
    classes = sorted(df["income_class"].dropna().unique())
    colors = ["#2878B5", "#D66027"]
    fig, axes = plt.subplots(4, 2, figsize=(14, 17))
    for ax, col in zip(axes.flat, numeric_cols):
        for label, color in zip(classes, colors):
            values = df.loc[df["income_class"] == label, col].dropna().to_numpy()
            if col in skewed_cols:
                values = np.log1p(values)
            ax.hist(
                values,
                bins=40,
                density=True,
                histtype="step",
                linewidth=1.6,
                color=color,
                label=label,
            )
        ax.set_title(col)
        ax.set_xlabel("log1p(value)" if col in skewed_cols else "value")
        ax.set_ylabel("density within class")
        ax.legend(fontsize=8)
    axes.flat[-1].axis("off")
    fig.suptitle("Numeric distributions by income class", fontsize=15)
    fig.tight_layout()
    show_and_save("eda", 14, figures_dir)


def plot_numeric_boxplots(df, figures_dir):
    """Input: cleaned EDA frame and figure directory. Return: None; display and save the figure."""
    numeric_cols = NUMERIC_COLUMNS
    skewed_cols = set(MONEY_COLUMNS)
    classes = sorted(df["income_class"].dropna().unique())
    fig, axes = plt.subplots(4, 2, figsize=(14, 17))
    for ax, col in zip(axes.flat, numeric_cols):
        groups = []
        for label in classes:
            values = df.loc[df["income_class"] == label, col].dropna().to_numpy()
            groups.append(np.log1p(values) if col in skewed_cols else values)
        ax.boxplot(groups, tick_labels=classes, showfliers=False)
        ax.set_title(col)
        ax.set_ylabel("log1p(value)" if col in skewed_cols else "value")
        ax.tick_params(axis="x", labelrotation=15)
    axes.flat[-1].axis("off")
    fig.suptitle("Numeric boxplots by income class (outlier points hidden)", fontsize=15)
    fig.tight_layout()
    show_and_save("eda", 16, figures_dir)


def plot_numeric_correlations(df, figures_dir):
    """Input: cleaned EDA frame and figure directory. Return: None; display and save the figure."""
    numeric_cols = NUMERIC_COLUMNS
    corr = df[numeric_cols].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(9, 7))
    heat = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(numeric_cols)), labels=numeric_cols, rotation=55, ha="right")
    ax.set_yticks(range(len(numeric_cols)), labels=numeric_cols)
    for i in range(len(numeric_cols)):
        for j in range(len(numeric_cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(heat, ax=ax, label="Pearson r")
    fig.tight_layout()
    show_and_save("eda", 20, figures_dir)


def plot_categorical_associations(df, figures_dir):
    """Input: cleaned EDA frame and figure directory. Return: None; display and save the figure."""
    numeric_cols = NUMERIC_COLUMNS
    categorical_cols = [c for c in df.columns if c not in numeric_cols and c != "income_class"]
    constant_cols = [c for c in categorical_cols if df[c].nunique(dropna=False) == 1]
    print("Excluded constant columns:", constant_cols)
    cat_frame = df[[c for c in categorical_cols if c not in constant_cols] + ["income_class"]]
    codes = {c: pd.factorize(cat_frame[c].fillna("Missing"))[0] for c in cat_frame.columns}

    def cramers_v(a, b):
        """Return Cramer's V for two arrays of integer category codes."""
        n_a, n_b = (a.max() + 1, b.max() + 1)
        table = np.bincount(a * n_b + b, minlength=n_a * n_b).reshape(n_a, n_b)
        return association(table, method="cramer")

    names = list(codes)
    cramer = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            cramer.loc[left, right] = cramer.loc[right, left] = cramers_v(codes[left], codes[right])
    order = cramer["income_class"].sort_values(ascending=False).index
    cramer = cramer.loc[order, order]
    fig, ax = plt.subplots(figsize=(15, 13))
    heat = ax.imshow(cramer, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(order)), labels=order, rotation=70, ha="right", fontsize=8)
    ax.set_yticks(range(len(order)), labels=order, fontsize=8)
    for i in range(len(order)):
        for j in range(len(order)):
            if i != j and cramer.iloc[i, j] >= 0.5:
                ax.text(
                    j,
                    i,
                    f"{cramer.iloc[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white",
                )
    fig.colorbar(heat, ax=ax, label="Cramér's V")
    ax.set_title("Association between categorical features and income class (V >= 0.5 labelled)")
    fig.tight_layout()
    show_and_save("eda", 22, figures_dir)
    pairs = cramer.drop(index="income_class", columns="income_class").stack()
    pairs = pairs[[a < b for a, b in pairs.index]].sort_values(ascending=False)
    print("Most associated feature pairs:")
    display(pairs.head(15).round(3).to_frame("cramers_v"))
    print("Association with income_class:")
    display(cramer["income_class"].drop("income_class").round(3).to_frame("cramers_v"))


def display_outlier_summary(df):
    """Input: cleaned EDA frame. Return: None; display zero rates and IQR diagnostics."""
    numeric_cols = NUMERIC_COLUMNS

    def iqr_outlier_rate(values):
        """Return the percentage outside 1.5 IQR fences, or NaN for zero IQR."""
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            return np.nan
        return ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).mean() * 100

    is_high = df["income_class"].eq("50000+.")
    outlier_rows = []
    for col in numeric_cols:
        values = df[col]
        nonzero = values > 0
        outlier_rows.append(
            {
                "feature": col,
                "zero_rate_pct": (~nonzero).mean() * 100,
                "IQR_outlier_rate_all_pct": iqr_outlier_rate(values),
                "IQR_outlier_rate_nonzero_pct": iqr_outlier_rate(values[nonzero]),
                "max": values.max(),
                "rows_at_max": int(values.eq(values.max()).sum()),
                "high_income_rate_if_nonzero_pct": is_high[nonzero].mean() * 100,
                "high_income_rate_if_zero_pct": is_high[~nonzero].mean() * 100,
            }
        )
    display(pd.DataFrame(outlier_rows).set_index("feature").round(2))
