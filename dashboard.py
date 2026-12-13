"""
=============================================================================
Project Name   : Interactive Sales Dashboard
Week           : Week 6 - Data Visualization Mastery with Seaborn & Plotly
Internship     : Developers Arena Python Internship
Description    : End-to-end visualization pipeline that loads and enriches
                 sales_data.csv, builds publication-ready Seaborn statistical
                 charts and a coordinated 2x2 dashboard, generates interactive
                 Plotly dashboards (dropdowns, hover tooltips, animations),
                 exports a branded multi-page PDF report, and produces an
                 animated dashboard_demo.gif.
=============================================================================
"""

from __future__ import annotations

from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")  # Headless rendering for reliable PNG/PDF/GIF generation
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from PIL import Image
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import seaborn as sns


# ---------------------------------------------------------------------------
# Project Paths & Cohesive Brand Theme ("Apex Retail Analytics")
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "sales_data.csv"
VIS_DIR = BASE_DIR / "visualizations"
PDF_REPORT_FILE = BASE_DIR / "sales_dashboard_report.pdf"
DEMO_GIF_FILE = BASE_DIR / "dashboard_demo.gif"

REQUIRED_COLUMNS = {
    "Date",
    "Product",
    "Quantity",
    "Price",
    "Customer_ID",
    "Region",
    "Total_Sales",
}

BRAND_NAVY = "#0F172A"
BRAND_SLATE = "#475569"
BRAND_GRID = "#E2E8F0"
BRAND_BG = "#F8FAFC"
BRAND_ACCENT = "#2563EB"

PRODUCT_ORDER = ["Laptop", "Tablet", "Phone", "Headphones", "Monitor"]
PRODUCT_PALETTE = {
    "Laptop": "#2563EB",
    "Tablet": "#0D9488",
    "Phone": "#6366F1",
    "Headphones": "#F59E0B",
    "Monitor": "#EF4444",
}

REGION_ORDER = ["North", "South", "East", "West"]
REGION_PALETTE = {
    "North": "#2563EB",
    "South": "#0D9488",
    "East": "#6366F1",
    "West": "#F59E0B",
}

SEGMENT_ORDER = ["Standard", "Growth", "Premium", "VIP"]
SEGMENT_PALETTE = {
    "Standard": "#64748B",
    "Growth": "#0D9488",
    "Premium": "#2563EB",
    "VIP": "#6366F1",
}


def apply_brand_theme() -> None:
    """Applies a unified Seaborn and Matplotlib visual theme across all charts."""
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        rc={
            "axes.facecolor": "#FFFFFF",
            "figure.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "grid.color": BRAND_GRID,
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "axes.titlecolor": BRAND_NAVY,
            "axes.labelcolor": BRAND_SLATE,
            "xtick.color": BRAND_SLATE,
            "ytick.color": BRAND_SLATE,
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        },
    )


def format_inr_lakhs(value: float, _pos: int | None = None) -> str:
    """Formats rupee values into concise Lakhs (₹X.XL) or thousands (₹XK)."""
    if abs(value) >= 100_000:
        return f"₹{value / 100_000:.1f}L"
    if abs(value) >= 1_000:
        return f"₹{value / 1_000:.0f}K"
    return f"₹{value:,.0f}"


def style_clean_axes(ax: plt.Axes, title: str, xlabel: str = "", ylabel: str = "") -> None:
    """Applies consistent typography and spine removal to a Matplotlib Axes."""
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=12, color=BRAND_NAVY, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, fontweight="bold", color=BRAND_SLATE)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold", color=BRAND_SLATE)
    sns.despine(ax=ax, top=True, right=True)


def assign_customer_segment(total_sales: float) -> str:
    """Segments orders/customers into value tiers aligned with order quartiles."""
    if total_sales < 40_000:
        return "Standard"
    if total_sales < 100_000:
        return "Growth"
    if total_sales < 175_000:
        return "Premium"
    return "VIP"


def assign_order_size(quantity: int) -> str:
    """Categorizes order quantity into Small, Medium, or Bulk tiers."""
    if quantity <= 3:
        return "Small (1-3)"
    if quantity <= 6:
        return "Medium (4-6)"
    return "Bulk (7-9)"


# ---------------------------------------------------------------------------
# Data Loading & Feature Engineering
# ---------------------------------------------------------------------------
def load_and_prepare_data(csv_path: Path = DATA_FILE) -> pd.DataFrame:
    """
    Loads sales_data.csv, validates schema and calculation integrity,
    and engineers time, product, and customer segmentation features.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError("Dataset is empty.")

    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    cleaned = df.copy()
    for col in ("Product", "Customer_ID", "Region"):
        cleaned[col] = cleaned[col].astype(str).str.strip()

    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="raise")
    cleaned["Quantity"] = pd.to_numeric(cleaned["Quantity"], errors="raise").astype(int)
    cleaned["Price"] = pd.to_numeric(cleaned["Price"], errors="raise").astype(float)
    cleaned["Total_Sales"] = pd.to_numeric(cleaned["Total_Sales"], errors="raise").astype(float)

    # Validate arithmetic integrity
    mismatch_mask = (cleaned["Quantity"] * cleaned["Price"] - cleaned["Total_Sales"]).abs() > 1e-6
    if mismatch_mask.any():
        raise ValueError(f"Found {int(mismatch_mask.sum())} Total_Sales calculation mismatches.")

    cleaned = cleaned.drop_duplicates().sort_values("Date").reset_index(drop=True)

    # Feature engineering
    cleaned["Month_Num"] = cleaned["Date"].dt.month
    cleaned["Month_Label"] = cleaned["Date"].dt.to_period("M").astype(str)
    cleaned["Day_of_Week"] = cleaned["Date"].dt.day_name()
    cleaned["Day_of_Year"] = cleaned["Date"].dt.day_of_year
    cleaned["Rolling_7D_Sales"] = cleaned["Total_Sales"].rolling(window=7, min_periods=1).mean()
    cleaned["Customer_Segment"] = cleaned["Total_Sales"].apply(assign_customer_segment)
    cleaned["Order_Size"] = cleaned["Quantity"].apply(assign_order_size)

    # Enforce ordered categoricals for consistent chart ordering
    cleaned["Product"] = pd.Categorical(cleaned["Product"], categories=PRODUCT_ORDER, ordered=True)
    cleaned["Region"] = pd.Categorical(cleaned["Region"], categories=REGION_ORDER, ordered=True)
    cleaned["Customer_Segment"] = pd.Categorical(
        cleaned["Customer_Segment"], categories=SEGMENT_ORDER, ordered=True
    )
    return cleaned


def compute_summary_kpis(df: pd.DataFrame) -> dict[str, object]:
    """Computes executive KPIs, product/region leaders, and statistical test results."""
    product_summary = (
        df.groupby("Product", observed=False, as_index=False)
        .agg(
            Orders=("Customer_ID", "count"),
            Units=("Quantity", "sum"),
            Revenue=("Total_Sales", "sum"),
            Avg_Price=("Price", "mean"),
            Median_Sales=("Total_Sales", "median"),
        )
        .sort_values("Revenue", ascending=False)
    )
    region_summary = (
        df.groupby("Region", observed=False, as_index=False)
        .agg(
            Orders=("Customer_ID", "count"),
            Units=("Quantity", "sum"),
            Revenue=("Total_Sales", "sum"),
            Avg_Order=("Total_Sales", "mean"),
        )
        .sort_values("Revenue", ascending=False)
    )
    segment_summary = (
        df.groupby("Customer_Segment", observed=False, as_index=False)
        .agg(
            Customers=("Customer_ID", "count"),
            Revenue=("Total_Sales", "sum"),
            Avg_Spend=("Total_Sales", "mean"),
        )
    )
    monthly_summary = (
        df.groupby("Month_Label", as_index=False)
        .agg(Orders=("Customer_ID", "count"), Revenue=("Total_Sales", "sum"))
        .sort_values("Month_Label")
    )

    # Kruskal-Wallis H-test across Customer Segments and Products
    seg_groups = [
        grp["Total_Sales"].values for _, grp in df.groupby("Customer_Segment", observed=False)
    ]
    kw_stat_seg, kw_p_seg = stats.kruskal(*seg_groups)

    prod_groups = [grp["Price"].values for _, grp in df.groupby("Product", observed=False)]
    kw_stat_prod, kw_p_prod = stats.kruskal(*prod_groups)

    corr_matrix = df[["Quantity", "Price", "Total_Sales", "Month_Num", "Day_of_Year"]].corr()

    return {
        "total_revenue": float(df["Total_Sales"].sum()),
        "total_orders": int(len(df)),
        "total_units": int(df["Quantity"].sum()),
        "avg_order_value": float(df["Total_Sales"].mean()),
        "median_order_value": float(df["Total_Sales"].median()),
        "top_product": str(product_summary.iloc[0]["Product"]),
        "top_product_revenue": float(product_summary.iloc[0]["Revenue"]),
        "top_region": str(region_summary.iloc[0]["Region"]),
        "top_region_revenue": float(region_summary.iloc[0]["Revenue"]),
        "peak_month": str(monthly_summary.sort_values("Revenue", ascending=False).iloc[0]["Month_Label"]),
        "peak_month_revenue": float(monthly_summary["Revenue"].max()),
        "kw_p_segment": float(kw_p_seg),
        "kw_p_product_price": float(kw_p_prod),
        "corr_qty_sales": float(corr_matrix.loc["Quantity", "Total_Sales"]),
        "corr_price_sales": float(corr_matrix.loc["Price", "Total_Sales"]),
        "product_summary": product_summary,
        "region_summary": region_summary,
        "segment_summary": segment_summary,
        "monthly_summary": monthly_summary,
        "corr_matrix": corr_matrix,
    }


# ---------------------------------------------------------------------------
# Day 1–4: Seaborn Static & Multi-Plot Visualizations
# ---------------------------------------------------------------------------
def build_day1_seaborn_basics(df: pd.DataFrame, out_dir: Path = VIS_DIR) -> Path:
    """Day 1: Seaborn Basics — Product Revenue Bar Plot & Daily Sales Trend Line."""
    apply_brand_theme()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)

    # Left: Barplot of Total Revenue by Product
    prod_totals = (
        df.groupby("Product", observed=False)["Total_Sales"]
        .sum()
        .reindex(PRODUCT_ORDER)
        .reset_index()
    )
    sns.barplot(
        data=prod_totals,
        x="Product",
        y="Total_Sales",
        hue="Product",
        palette=PRODUCT_PALETTE,
        legend=False,
        ax=axes[0],
    )
    style_clean_axes(axes[0], "1A. Total Revenue by Product", "Product Category", "Total Revenue (₹)")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(format_inr_lakhs))
    axes[0].set_ylim(0, prod_totals["Total_Sales"].max() * 1.18)
    for patch in axes[0].patches:
        h = patch.get_height()
        axes[0].text(
            patch.get_x() + patch.get_width() / 2,
            h + prod_totals["Total_Sales"].max() * 0.02,
            format_inr_lakhs(h),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=BRAND_NAVY,
        )

    # Right: Lineplot of Daily Sales + 7-Day Rolling Mean
    sns.lineplot(
        data=df,
        x="Date",
        y="Total_Sales",
        color="#94A3B8",
        alpha=0.55,
        linewidth=1.4,
        label="Daily Order Sales",
        ax=axes[1],
    )
    sns.lineplot(
        data=df,
        x="Date",
        y="Rolling_7D_Sales",
        color=BRAND_ACCENT,
        linewidth=2.6,
        label="7-Day Rolling Average",
        ax=axes[1],
    )
    style_clean_axes(axes[1], "1B. Daily Sales & 7-Day Moving Trend", "Order Date", "Sales Value (₹)")
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(format_inr_lakhs))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    fig.suptitle(
        "Day 1 — Seaborn Fundamentals: Product Revenue & Sales Trend",
        fontsize=14,
        fontweight="bold",
        color=BRAND_NAVY,
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "01_seaborn_basics.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_day2_statistical_plots(df: pd.DataFrame, kpis: dict, out_dir: Path = VIS_DIR) -> Path:
    """Day 2: Statistical Visualizations — Box Plot (Price) & Violin Plot (Segments)."""
    apply_brand_theme()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6), dpi=150)

    # Left: Boxplot + Stripplot for Unit Price Distribution by Product
    sns.boxplot(
        data=df,
        x="Product",
        y="Price",
        hue="Product",
        palette=PRODUCT_PALETTE,
        width=0.52,
        linewidth=1.4,
        dodge=False,
        legend=False,
        ax=axes[0],
    )
    sns.stripplot(
        data=df,
        x="Product",
        y="Price",
        color=BRAND_NAVY,
        alpha=0.45,
        size=4.5,
        jitter=0.16,
        ax=axes[0],
    )
    style_clean_axes(axes[0], "2A. Unit Price Distribution by Product (Box + Strip)", "Product", "Unit Price (₹)")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(format_inr_lakhs))
    medians = df.groupby("Product", observed=False)["Price"].median().reindex(PRODUCT_ORDER)
    for idx, med in enumerate(medians):
        axes[0].text(
            idx,
            med + 1400,
            f"Med: ₹{med:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color=BRAND_NAVY,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor="#CBD5E1", alpha=0.88),
        )

    # Right: Violin plot of Total Sales across Customer Segments
    sns.violinplot(
        data=df,
        x="Customer_Segment",
        y="Total_Sales",
        hue="Customer_Segment",
        palette=SEGMENT_PALETTE,
        inner="quartile",
        linewidth=1.3,
        dodge=False,
        legend=False,
        ax=axes[1],
    )
    style_clean_axes(
        axes[1],
        "2B. Order Spend Density by Customer Segment (Violin)",
        "Customer Value Segment",
        "Total Sales (₹)",
    )
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(format_inr_lakhs))

    seg_counts = df["Customer_Segment"].value_counts().reindex(SEGMENT_ORDER)
    seg_means = df.groupby("Customer_Segment", observed=False)["Total_Sales"].mean().reindex(SEGMENT_ORDER)
    seg_maxs = df.groupby("Customer_Segment", observed=False)["Total_Sales"].max().reindex(SEGMENT_ORDER)
    for idx, seg in enumerate(SEGMENT_ORDER):
        y_pos = seg_maxs[seg] + (68_000 if seg == "VIP" else 28_000)
        axes[1].text(
            idx,
            y_pos,
            f"n={seg_counts[seg]}\nμ={format_inr_lakhs(seg_means[seg])}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=BRAND_SLATE,
        )
    axes[1].set_ylim(0, df["Total_Sales"].max() * 1.33)
    axes[1].text(
        0.02,
        0.96,
        f"Kruskal-Wallis p = {kpis['kw_p_segment']:.2e}\n(Significant tier separation)",
        transform=axes[1].transAxes,
        va="top",
        fontsize=8.5,
        color=BRAND_NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=BRAND_BG, edgecolor="#CBD5E1"),
    )

    fig.suptitle(
        "Day 2 — Statistical Distributions: Pricing Spread & Customer Segmentation",
        fontsize=14,
        fontweight="bold",
        color=BRAND_NAVY,
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "02_statistical_distributions.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_day3_heatmaps(df: pd.DataFrame, kpis: dict, out_dir: Path = VIS_DIR) -> Path:
    """Day 3: Correlation Matrix Heatmap & Region x Product Revenue Pivot Heatmap."""
    apply_brand_theme()
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=150)

    # Left: Correlation Heatmap with upper-triangle mask
    corr = kpis["corr_matrix"]
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.8,
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
        ax=axes[0],
    )
    style_clean_axes(axes[0], "3A. Numerical Feature Correlation Matrix")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].tick_params(axis="y", rotation=0)

    # Right: Region x Product Total Revenue Pivot Heatmap (in ₹ Lakhs)
    pivot_rev = (
        pd.pivot_table(
            df,
            values="Total_Sales",
            index="Region",
            columns="Product",
            aggfunc="sum",
            observed=False,
            fill_value=0,
        )
        .reindex(index=REGION_ORDER, columns=PRODUCT_ORDER)
    )
    pivot_lakhs = pivot_rev / 100_000.0
    annot_labels = pivot_lakhs.map(lambda v: f"₹{v:.1f}L")

    sns.heatmap(
        pivot_lakhs,
        annot=annot_labels,
        fmt="",
        cmap="YlGnBu",
        linewidths=1.0,
        linecolor="#FFFFFF",
        cbar_kws={"shrink": 0.85, "label": "Revenue (₹ Lakhs)"},
        ax=axes[1],
    )
    style_clean_axes(axes[1], "3B. Region × Product Revenue Heatmap", "Product", "Region")
    axes[1].tick_params(axis="y", rotation=0)

    fig.suptitle(
        "Day 3 — Heatmaps & Correlations: Revenue Drivers & Regional Matrix",
        fontsize=14,
        fontweight="bold",
        color=BRAND_NAVY,
        y=1.02,
    )
    fig.tight_layout()
    out_path = out_dir / "03_correlation_and_region_heatmaps.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_day4_2x2_dashboard(df: pd.DataFrame, kpis: dict, out_dir: Path = VIS_DIR) -> Path:
    """Day 4: Coordinated 2x2 Seaborn Executive Dashboard with KPI Header."""
    apply_brand_theme()
    fig = plt.figure(figsize=(15.5, 10.5), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")

    # Top Title & KPI Banner
    fig.text(
        0.04,
        0.96,
        "APEX RETAIL ANALYTICS — EXECUTIVE SALES DASHBOARD",
        fontsize=16,
        fontweight="bold",
        color=BRAND_NAVY,
    )
    fig.text(
        0.04,
        0.935,
        (
            f"Period: Jan–Apr 2024  |  Total Revenue: ₹{kpis['total_revenue']:,.0f}  |  "
            f"Orders: {kpis['total_orders']}  |  Avg Order: ₹{kpis['avg_order_value']:,.0f}  |  "
            f"Top Product: {kpis['top_product']}  |  Top Region: {kpis['top_region']}"
        ),
        fontsize=10,
        color=BRAND_SLATE,
        bbox=dict(boxstyle="round,pad=0.45", facecolor=BRAND_BG, edgecolor="#CBD5E1"),
    )

    gs = fig.add_gridspec(2, 2, top=0.89, bottom=0.06, left=0.06, right=0.97, hspace=0.34, wspace=0.24)

    # Panel 1 (Top-Left): Monthly Revenue & Order Count Trend
    ax1 = fig.add_subplot(gs[0, 0])
    monthly = kpis["monthly_summary"]
    sns.barplot(
        data=monthly,
        x="Month_Label",
        y="Revenue",
        color=BRAND_ACCENT,
        alpha=0.88,
        ax=ax1,
    )
    style_clean_axes(ax1, "1. Monthly Sales Revenue Trend", "Month", "Revenue (₹)")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(format_inr_lakhs))
    ax1.set_ylim(0, monthly["Revenue"].max() * 1.2)
    for idx, row in monthly.reset_index(drop=True).iterrows():
        ax1.text(
            idx,
            row["Revenue"] + monthly["Revenue"].max() * 0.03,
            f"{format_inr_lakhs(row['Revenue'])}\n({int(row['Orders'])} ord)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=BRAND_NAVY,
        )

    # Panel 2 (Top-Right): Product Performance (Horizontal Bar)
    ax2 = fig.add_subplot(gs[0, 1])
    prod_df = kpis["product_summary"].copy()
    prod_df["Product"] = prod_df["Product"].astype(str)
    prod_df = prod_df.sort_values("Revenue", ascending=False).reset_index(drop=True)
    sns.barplot(
        data=prod_df,
        y="Product",
        x="Revenue",
        order=prod_df["Product"].tolist(),
        hue="Product",
        palette=PRODUCT_PALETTE,
        dodge=False,
        legend=False,
        ax=ax2,
    )
    style_clean_axes(ax2, "2. Product Performance Ranking", "Total Revenue (₹)", "Product")
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(format_inr_lakhs))
    ax2.set_xlim(0, prod_df["Revenue"].max() * 1.32)
    for idx, row in prod_df.iterrows():
        ax2.text(
            row["Revenue"] + prod_df["Revenue"].max() * 0.02,
            idx,
            f"{format_inr_lakhs(row['Revenue'])} ({int(row['Units'])} units)",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=BRAND_NAVY,
        )

    # Panel 3 (Bottom-Left): Customer Segmentation Box + Strip Plot
    ax3 = fig.add_subplot(gs[1, 0])
    sns.boxplot(
        data=df,
        x="Customer_Segment",
        y="Total_Sales",
        hue="Customer_Segment",
        palette=SEGMENT_PALETTE,
        width=0.52,
        dodge=False,
        legend=False,
        ax=ax3,
    )
    sns.stripplot(
        data=df,
        x="Customer_Segment",
        y="Total_Sales",
        color=BRAND_NAVY,
        alpha=0.35,
        size=3.8,
        jitter=0.16,
        ax=ax3,
    )
    style_clean_axes(ax3, "3. Customer Segment Spend Distribution", "Customer Segment", "Order Value (₹)")
    ax3.yaxis.set_major_formatter(plt.FuncFormatter(format_inr_lakhs))

    # Panel 4 (Bottom-Right): Region x Product Heatmap
    ax4 = fig.add_subplot(gs[1, 1])
    pivot_lakhs = (
        pd.pivot_table(
            df,
            values="Total_Sales",
            index="Region",
            columns="Product",
            aggfunc="sum",
            observed=False,
            fill_value=0,
        )
        .reindex(index=REGION_ORDER, columns=PRODUCT_ORDER)
        / 100_000.0
    )
    sns.heatmap(
        pivot_lakhs,
        annot=pivot_lakhs.map(lambda v: f"{v:.1f}L"),
        fmt="",
        cmap="Blues",
        linewidths=0.8,
        cbar_kws={"label": "₹ Lakhs"},
        ax=ax4,
    )
    style_clean_axes(ax4, "4. Region × Product Revenue Matrix (₹ Lakhs)", "Product", "Region")
    ax4.tick_params(axis="y", rotation=0)

    out_path = out_dir / "04_seaborn_2x2_dashboard.png"
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Day 5–6: Interactive Plotly Visualizations & Integrated HTML Dashboard
# ---------------------------------------------------------------------------
def build_day5_plotly_dropdown_trend(df: pd.DataFrame, out_dir: Path = VIS_DIR) -> tuple[go.Figure, Path]:
    """Day 5A: Interactive Sales Trend with Product Filter Dropdown & Rich Hover."""
    fig = go.Figure()

    # Trace 0: All Products combined daily orders
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Total_Sales"],
            mode="lines+markers",
            name="All Products",
            line=dict(color=BRAND_ACCENT, width=2.2),
            marker=dict(size=7, color=df["Product"].map(PRODUCT_PALETTE)),
            customdata=np.stack(
                [df["Product"], df["Region"], df["Quantity"], df["Price"], df["Customer_Segment"]],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{x|%Y-%m-%d}</b><br>"
                "Product: %{customdata[0]}<br>"
                "Region: %{customdata[1]}<br>"
                "Segment: %{customdata[4]}<br>"
                "Qty: %{customdata[2]} × ₹%{customdata[3]:,.0f}<br>"
                "<b>Total Sales: ₹%{y:,.0f}</b><extra></extra>"
            ),
            visible=True,
        )
    )

    # Individual product traces controlled via dropdown
    for prod in PRODUCT_ORDER:
        sub = df[df["Product"] == prod]
        fig.add_trace(
            go.Scatter(
                x=sub["Date"],
                y=sub["Total_Sales"],
                mode="lines+markers",
                name=prod,
                line=dict(color=PRODUCT_PALETTE[prod], width=2.5),
                marker=dict(size=8, color=PRODUCT_PALETTE[prod]),
                customdata=np.stack(
                    [sub["Product"], sub["Region"], sub["Quantity"], sub["Price"], sub["Customer_Segment"]],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{x|%Y-%m-%d}</b><br>"
                    "Product: %{customdata[0]}<br>"
                    "Region: %{customdata[1]}<br>"
                    "Segment: %{customdata[4]}<br>"
                    "Qty: %{customdata[2]} × ₹%{customdata[3]:,.0f}<br>"
                    "<b>Total Sales: ₹%{y:,.0f}</b><extra></extra>"
                ),
                visible=False,
            )
        )

    buttons = [
        dict(
            label="All Products",
            method="update",
            args=[
                {"visible": [True] + [False] * len(PRODUCT_ORDER)},
                {"title": "Interactive Sales Trend — All Products (Hover for Order Details)"},
            ],
        )
    ]
    for i, prod in enumerate(PRODUCT_ORDER):
        vis = [False] * (1 + len(PRODUCT_ORDER))
        vis[i + 1] = True
        buttons.append(
            dict(
                label=prod,
                method="update",
                args=[
                    {"visible": vis},
                    {"title": f"Interactive Sales Trend — {prod} Only"},
                ],
            )
        )

    fig.update_layout(
        title="Interactive Sales Trend — All Products (Use Dropdown to Filter)",
        template="plotly_white",
        height=460,
        hovermode="closest",
        xaxis_title="Order Date",
        yaxis_title="Total Sales (₹)",
        updatemenus=[
            dict(
                buttons=buttons,
                direction="down",
                showactive=True,
                x=1.0,
                xanchor="right",
                y=1.15,
                yanchor="top",
                bgcolor="#F8FAFC",
                bordercolor="#CBD5E1",
            )
        ],
        margin=dict(l=60, r=30, t=80, b=50),
    )

    out_path = out_dir / "05_plotly_sales_trend_dropdown.html"
    fig.write_html(out_path, include_plotlyjs=True)
    return fig, out_path


def build_day5_plotly_animated_scatter(df: pd.DataFrame, out_dir: Path = VIS_DIR) -> tuple[go.Figure, Path]:
    """Day 5B: Animated Monthly Price vs Total Sales Bubble Chart."""
    plot_df = df.copy()
    plot_df["Product"] = plot_df["Product"].astype(str)
    plot_df["Region"] = plot_df["Region"].astype(str)
    plot_df["Customer_Segment"] = plot_df["Customer_Segment"].astype(str)

    fig = px.scatter(
        plot_df,
        x="Price",
        y="Total_Sales",
        size="Quantity",
        color="Product",
        color_discrete_map=PRODUCT_PALETTE,
        animation_frame="Month_Label",
        hover_name="Customer_ID",
        hover_data={
            "Region": True,
            "Customer_Segment": True,
            "Quantity": True,
            "Price": ":,.0f",
            "Total_Sales": ":,.0f",
            "Month_Label": False,
        },
        range_x=[0, 54_000],
        range_y=[0, 410_000],
        size_max=28,
        title="Monthly Sales Evolution: Price vs Revenue (Animated by Month)",
        template="plotly_white",
        height=480,
    )
    fig.update_layout(
        xaxis_title="Unit Price (₹)",
        yaxis_title="Total Order Sales (₹)",
        margin=dict(l=60, r=30, t=70, b=50),
    )

    out_path = out_dir / "06_plotly_animated_scatter.html"
    fig.write_html(out_path, include_plotlyjs=True)
    return fig, out_path


def build_day6_integrated_html_dashboard(
    df: pd.DataFrame,
    kpis: dict,
    fig_trend: go.Figure,
    fig_anim: go.Figure,
    out_dir: Path = VIS_DIR,
) -> Path:
    """
    Day 6: Combines KPI summary cards, interactive sales trend (with dropdown),
    animated scatter plot, customer segmentation treemap, and region/product
    box & heatmap panels into a single self-contained HTML dashboard.
    """
    # Panel 3: Interactive Sunburst / Treemap for Customer Segmentation
    seg_df = df.copy()
    seg_df["Region"] = seg_df["Region"].astype(str)
    seg_df["Customer_Segment"] = seg_df["Customer_Segment"].astype(str)
    seg_df["Product"] = seg_df["Product"].astype(str)

    fig_seg = px.treemap(
        seg_df,
        path=[px.Constant("All Sales"), "Region", "Customer_Segment", "Product"],
        values="Total_Sales",
        color="Customer_Segment",
        color_discrete_map={**SEGMENT_PALETTE, "(?)": "#1E293B"},
        title="Customer Segmentation Hierarchy (Region → Value Tier → Product)",
        template="plotly_white",
        height=450,
    )
    fig_seg.update_traces(
        hovertemplate="<b>%{label}</b><br>Revenue: ₹%{value:,.0f}<br>Share of Parent: %{percentParent:.1%}<extra></extra>"
    )

    # Panel 4: Interactive Box Plot + Region Bar Comparison
    fig_sub = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Unit Price Distribution by Product (Interactive Box)",
            "Regional Revenue & Average Order Value",
        ),
        horizontal_spacing=0.12,
    )
    for prod in PRODUCT_ORDER:
        sub = seg_df[seg_df["Product"] == prod]
        fig_sub.add_trace(
            go.Box(
                y=sub["Price"],
                name=prod,
                marker_color=PRODUCT_PALETTE[prod],
                boxmean="sd",
                hovertemplate=f"<b>{prod}</b><br>Price: ₹%{{y:,.0f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    reg_df = kpis["region_summary"].copy()
    fig_sub.add_trace(
        go.Bar(
            x=reg_df["Region"].astype(str),
            y=reg_df["Revenue"],
            marker_color=[REGION_PALETTE[str(r)] for r in reg_df["Region"]],
            name="Regional Revenue",
            showlegend=False,
            customdata=np.stack([reg_df["Orders"], reg_df["Avg_Order"]], axis=-1),
            hovertemplate=(
                "<b>%{x} Region</b><br>"
                "Total Revenue: ₹%{y:,.0f}<br>"
                "Orders: %{customdata[0]}<br>"
                "Avg Order: ₹%{customdata[1]:,.0f}<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )
    fig_sub.update_layout(
        template="plotly_white",
        height=440,
        margin=dict(l=55, r=30, t=60, b=45),
    )
    fig_sub.update_yaxes(title_text="Unit Price (₹)", row=1, col=1)
    fig_sub.update_yaxes(title_text="Total Revenue (₹)", row=1, col=2)

    # Render interactive fragments (embed Plotly JS once so HTML works offline)
    html_trend = fig_trend.to_html(full_html=False, include_plotlyjs=True)
    html_sub = fig_sub.to_html(full_html=False, include_plotlyjs=False)
    html_anim = fig_anim.to_html(full_html=False, include_plotlyjs=False)
    html_seg = fig_seg.to_html(full_html=False, include_plotlyjs=False)

    dashboard_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Apex Retail Analytics — Interactive Sales Dashboard</title>
  <style>
    :root {{
      --navy: #0F172A;
      --slate: #475569;
      --bg: #F1F5F9;
      --card: #FFFFFF;
      --border: #E2E8F0;
      --accent: #2563EB;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--navy);
    }}
    header {{
      background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
      color: #FFFFFF;
      padding: 24px 32px;
      box-shadow: 0 4px 12px rgba(15, 23, 42, 0.15);
    }}
    header h1 {{ margin: 0 0 6px 0; font-size: 24px; letter-spacing: 0.3px; }}
    header p {{ margin: 0; color: #CBD5E1; font-size: 14px; }}
    .container {{ max-width: 1380px; margin: 24px auto; padding: 0 20px 40px; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 16px;
      margin-bottom: 22px;
    }}
    .kpi-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-top: 4px solid var(--accent);
      border-radius: 10px;
      padding: 16px 20px;
      box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    }}
    .kpi-label {{ font-size: 12px; text-transform: uppercase; color: var(--slate); font-weight: 600; }}
    .kpi-value {{ font-size: 24px; font-weight: 700; margin: 6px 0 4px; color: var(--navy); }}
    .kpi-sub {{ font-size: 12px; color: #0D9488; font-weight: 600; }}
    .panel {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 16px;
      margin-bottom: 20px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }}
    .grid-2 {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(560px, 1fr));
      gap: 20px;
    }}
    footer {{
      text-align: center;
      color: var(--slate);
      font-size: 12.5px;
      margin-top: 18px;
    }}
  </style>
</head>
<body>
  <header>
    <h1>Apex Retail Analytics — Interactive Sales Dashboard</h1>
    <p>Week 6: Data Visualization Mastery with Seaborn &amp; Plotly  |  Dataset: 100 Orders (Jan–Apr 2024)</p>
  </header>
  <main class="container">
    <section class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Total Sales Revenue</div>
        <div class="kpi-value">₹{kpis['total_revenue']:,.0f}</div>
        <div class="kpi-sub">Peak Month: {kpis['peak_month']} (₹{kpis['peak_month_revenue']:,.0f})</div>
      </div>
      <div class="kpi-card" style="border-top-color:#0D9488;">
        <div class="kpi-label">Total Orders &amp; Units</div>
        <div class="kpi-value">{kpis['total_orders']} Orders</div>
        <div class="kpi-sub">{kpis['total_units']} Total Units Sold</div>
      </div>
      <div class="kpi-card" style="border-top-color:#6366F1;">
        <div class="kpi-label">Average Order Value</div>
        <div class="kpi-value">₹{kpis['avg_order_value']:,.0f}</div>
        <div class="kpi-sub">Median Order: ₹{kpis['median_order_value']:,.0f}</div>
      </div>
      <div class="kpi-card" style="border-top-color:#F59E0B;">
        <div class="kpi-label">Top Product &amp; Region</div>
        <div class="kpi-value">{kpis['top_product']} / {kpis['top_region']}</div>
        <div class="kpi-sub">Laptop: ₹{kpis['top_product_revenue']:,.0f} | North: ₹{kpis['top_region_revenue']:,.0f}</div>
      </div>
    </section>

    <section class="panel">
      {html_trend}
    </section>

    <section class="panel">
      {html_sub}
    </section>

    <section class="grid-2">
      <div class="panel">{html_anim}</div>
      <div class="panel">{html_seg}</div>
    </section>

    <footer>
      Developers Arena Python Internship — Week 6 Interactive Sales Dashboard | Hover, zoom, filter via dropdowns, or press Play on the monthly scatter animation.
    </footer>
  </main>
</body>
</html>
"""
    out_path = out_dir / "interactive_dashboard.html"
    out_path.write_text(dashboard_html, encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# Day 7: Branded PDF Report & Animated Demo GIF
# ---------------------------------------------------------------------------
def build_day7_pdf_report(
    kpis: dict,
    chart_paths: list[Path],
    pdf_path: Path = PDF_REPORT_FILE,
) -> Path:
    """Day 7: Creates a branded 4-page executive PDF report with embedded visuals."""
    with PdfPages(pdf_path) as pdf:
        # Page 1: Branded Executive Summary & Key Insights
        p1 = plt.figure(figsize=(8.5, 11))
        p1.patch.set_facecolor("#FFFFFF")
        ax = p1.add_axes([0.07, 0.05, 0.86, 0.90])
        ax.axis("off")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        ax.text(0.0, 0.97, "APEX RETAIL ANALYTICS", fontsize=11, fontweight="bold", color=BRAND_ACCENT)
        ax.text(0.0, 0.935, "INTERACTIVE SALES DASHBOARD REPORT", fontsize=19, fontweight="bold", color=BRAND_NAVY)
        ax.text(
            0.0,
            0.905,
            "Week 6: Data Visualization Mastery with Seaborn & Plotly  |  Jan 1 – Apr 9, 2024",
            fontsize=9.8,
            color=BRAND_SLATE,
        )
        ax.plot([0, 1], [0.888, 0.888], color="#CBD5E1", linewidth=1.2)

        kpi_box = (
            "EXECUTIVE KPI SUMMARY\n"
            f"• Total Sales Revenue      : ₹{kpis['total_revenue']:,.2f}\n"
            f"• Total Transactions       : {kpis['total_orders']} orders ({kpis['total_units']} units sold)\n"
            f"• Average Order Value      : ₹{kpis['avg_order_value']:,.2f} (Median: ₹{kpis['median_order_value']:,.2f})\n"
            f"• Top Performing Product   : {kpis['top_product']} — ₹{kpis['top_product_revenue']:,.2f}\n"
            f"• Top Performing Region    : {kpis['top_region']} — ₹{kpis['top_region_revenue']:,.2f}\n"
            f"• Peak Sales Month         : {kpis['peak_month']} — ₹{kpis['peak_month_revenue']:,.2f}\n"
            f"• Key Correlations         : Quantity ↔ Sales (r = {kpis['corr_qty_sales']:.2f}), "
            f"Price ↔ Sales (r = {kpis['corr_price_sales']:.2f})"
        )
        ax.text(
            0.0,
            0.86,
            kpi_box,
            fontsize=9.8,
            va="top",
            linespacing=1.55,
            color=BRAND_NAVY,
            bbox=dict(boxstyle="round,pad=0.6", facecolor=BRAND_BG, edgecolor="#CBD5E1"),
        )

        insights = (
            "VISUALIZATION INTERPRETATION & BUSINESS RECOMMENDATIONS\n\n"
            "1. Product Performance & Pricing Spread (Box & Bar Plots):\n"
            "   Laptops dominate total revenue (₹38.9L, 31.5% of total), followed by Tablets (₹28.8L) and\n"
            "   Phones (₹28.6L). Unit price box plots show wide pricing dispersion across Phones and Laptops,\n"
            "   while Monitors cluster at lower median unit prices (₹20,710 mean).\n\n"
            "2. Customer Value Segmentation (Violin & Treemap):\n"
            "   Orders divide cleanly into Standard (<₹40K), Growth (₹40K–₹100K), Premium (₹100K–₹175K),\n"
            "   and VIP (≥₹175K) tiers (Kruskal-Wallis p < 0.001). VIP buyers drive disproportionate revenue\n"
            "   through high-quantity bulk purchases (7–9 units) of flagship SKUs.\n\n"
            "3. Revenue Drivers & Regional Matrix (Heatmaps):\n"
            "   Quantity (r = 0.69) and Price (r = 0.65) correlate strongly with Total Sales while remaining\n"
            "   independent of each other (r = 0.01). North (₹39.8L) and South (₹37.4L) outperform West\n"
            "   (₹21.2L), signaling high-ROI opportunity for targeted West-region bundle campaigns.\n\n"
            "4. Temporal Sales Trajectory (Line & Animated Scatter):\n"
            "   Revenue dipped in February (₹26.6L) before surging 69% in March (₹44.9L). Aligning Q1-end\n"
            "   Laptop and Tablet inventory ahead of March spikes maximizes fulfillment capacity."
        )
        ax.text(0.0, 0.56, insights, fontsize=9.6, va="top", linespacing=1.45, color="#1E293B")
        ax.text(0.0, 0.02, "Generated automatically by dashboard.py  |  Page 1 of 4", fontsize=8.5, color=BRAND_SLATE)
        pdf.savefig(p1)
        plt.close(p1)

        # Pages 2–4: Embedded Seaborn Charts & 2x2 Dashboard
        page_titles = [
            "Page 2: Coordinated 2×2 Seaborn Executive Dashboard",
            "Page 3: Statistical Distributions — Box Plots & Violin Segmentation",
            "Page 4: Correlation Matrix & Region × Product Revenue Heatmaps",
        ]
        selected_charts = [chart_paths[3], chart_paths[1], chart_paths[2]]
        for title, img_path in zip(page_titles, selected_charts):
            page = plt.figure(figsize=(11, 8.5))
            page.patch.set_facecolor("#FFFFFF")
            page.text(0.04, 0.95, title, fontsize=13, fontweight="bold", color=BRAND_NAVY)
            ax_img = page.add_axes([0.03, 0.05, 0.94, 0.87])
            ax_img.axis("off")
            ax_img.imshow(plt.imread(img_path))
            pdf.savefig(page)
            plt.close(page)

    return pdf_path


def build_demo_gif(
    df: pd.DataFrame,
    kpis: dict,
    chart_paths: list[Path],
    gif_path: Path = DEMO_GIF_FILE,
) -> Path:
    """
    Creates an animated dashboard_demo.gif showcasing the interactive filtering
    walkthrough (All Products -> Laptop -> Tablet -> Phone) plus Seaborn dashboard
    views, sized consistently for GitHub README preview.
    """
    target_size = (1100, 720)
    frames: list[Image.Image] = []

    # 1. Interactive filter simulation frames (simulating Plotly dropdown walkthrough)
    filter_views = ["All Products", "Laptop", "Tablet", "Phone"]
    apply_brand_theme()

    for active_filter in filter_views:
        fig, ax = plt.subplots(figsize=(11, 7.2), dpi=100)
        fig.patch.set_facecolor("#F1F5F9")
        ax.set_facecolor("#FFFFFF")

        sub = df if active_filter == "All Products" else df[df["Product"] == active_filter]
        color = BRAND_ACCENT if active_filter == "All Products" else PRODUCT_PALETTE[active_filter]

        sns.lineplot(
            data=sub,
            x="Date",
            y="Total_Sales",
            marker="o",
            linewidth=2.3,
            markersize=6.5,
            color=color,
            ax=ax,
        )
        style_clean_axes(
            ax,
            f"Interactive Filter Demo — Active View: [{active_filter}]  |  "
            f"Orders: {len(sub)}  |  Revenue: ₹{sub['Total_Sales'].sum():,.0f}",
            "Order Date",
            "Total Sales (₹)",
        )
        ax.yaxis.set_major_formatter(plt.FuncFormatter(format_inr_lakhs))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.set_ylim(0, 410_000)

        # Simulated dropdown UI badge
        ax.text(
            0.99,
            0.97,
            f"Dropdown Filter ▼  {active_filter}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            fontweight="bold",
            color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.4", facecolor=color, edgecolor="none"),
        )

        # Highlight peak order callout
        peak_row = sub.loc[sub["Total_Sales"].idxmax()]
        ax.annotate(
            f"Peak: {peak_row['Customer_ID']} ({peak_row['Region']})\n₹{peak_row['Total_Sales']:,.0f}",
            xy=(peak_row["Date"], peak_row["Total_Sales"]),
            xytext=(15, -28),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            color=BRAND_NAVY,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF3C7", edgecolor="#F59E0B"),
            arrowprops=dict(arrowstyle="->", color="#F59E0B", lw=1.5),
        )

        fig.tight_layout(pad=2.0)
        tmp_frame = VIS_DIR / "_tmp_gif_frame.png"
        fig.savefig(tmp_frame, dpi=100)
        plt.close(fig)

        with Image.open(tmp_frame) as im:
            frames.append(im.convert("RGB").resize(target_size, Image.Resampling.LANCZOS))
        tmp_frame.unlink(missing_ok=True)

    # 2. Append static Seaborn showcase charts (2x2 Dashboard, Box/Violin, Heatmaps)
    for chart_path in [chart_paths[3], chart_paths[1], chart_paths[2]]:
        with Image.open(chart_path) as im:
            canvas = Image.new("RGB", target_size, (255, 255, 255))
            im_rgb = im.convert("RGB")
            im_rgb.thumbnail((target_size[0] - 20, target_size[1] - 20), Image.Resampling.LANCZOS)
            offset = ((target_size[0] - im_rgb.width) // 2, (target_size[1] - im_rgb.height) // 2)
            canvas.paste(im_rgb, offset)
            frames.append(canvas)

    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=1500,
        loop=0,
        optimize=True,
    )
    return gif_path


# ---------------------------------------------------------------------------
# Pipeline Runner & Validation
# ---------------------------------------------------------------------------
def run_pipeline() -> dict[str, object]:
    """Executes the full Week 6 visualization and reporting pipeline."""
    VIS_DIR.mkdir(parents=True, exist_ok=True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        df = load_and_prepare_data(DATA_FILE)
        kpis = compute_summary_kpis(df)

        p1 = build_day1_seaborn_basics(df, VIS_DIR)
        p2 = build_day2_statistical_plots(df, kpis, VIS_DIR)
        p3 = build_day3_heatmaps(df, kpis, VIS_DIR)
        p4 = build_day4_2x2_dashboard(df, kpis, VIS_DIR)

        fig_trend, p5 = build_day5_plotly_dropdown_trend(df, VIS_DIR)
        fig_anim, p6 = build_day5_plotly_animated_scatter(df, VIS_DIR)
        p7 = build_day6_integrated_html_dashboard(df, kpis, fig_trend, fig_anim, VIS_DIR)

        chart_paths = [p1, p2, p3, p4]
        pdf_path = build_day7_pdf_report(kpis, chart_paths, PDF_REPORT_FILE)
        gif_path = build_demo_gif(df, kpis, chart_paths, DEMO_GIF_FILE)

    outputs = {
        "rows": len(df),
        "total_revenue": kpis["total_revenue"],
        "charts": [p1, p2, p3, p4, p5, p6, p7],
        "pdf": pdf_path,
        "gif": gif_path,
    }
    return outputs


def main() -> int:
    print("=" * 70)
    print("WEEK 6: INTERACTIVE SALES DASHBOARD PIPELINE")
    print("=" * 70)
    outputs = run_pipeline()
    print(f"Processed Rows   : {outputs['rows']}")
    print(f"Total Revenue    : ₹{outputs['total_revenue']:,.2f}")
    print("Generated Files  :")
    for path in outputs["charts"]:
        print(f"  - {path.relative_to(BASE_DIR)} ({path.stat().st_size:,} bytes)")
    print(f"  - {outputs['pdf'].name} ({outputs['pdf'].stat().st_size:,} bytes)")
    print(f"  - {outputs['gif'].name} ({outputs['gif'].stat().st_size:,} bytes)")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
