# 📊 Week 6: Interactive Sales Dashboard

> *Developers Arena Python Internship — Data Visualization Mastery with Seaborn & Plotly*

## Project Overview
An end-to-end **Interactive Sales Dashboard** analyzing retail transaction performance across `sales_data.csv` (100 transactions from January 1 to April 9, 2024). Built under the cohesive **Apex Retail Analytics** visual system, the project progresses through a structured 7-day workflow:
- **Sales Trends:** Daily transaction trajectories, 7-day rolling averages, and monthly revenue progression (`₹41.2L` in Jan → `₹26.6L` in Feb → `₹44.9L` in Mar).
- **Customer Segmentation:** Order-value segmentation (`Standard`, `Growth`, `Premium`, `VIP`) validated via violin density plots and non-parametric Kruskal-Wallis significance testing, plus hierarchical Treemap drill-downs.
- **Product & Regional Performance:** Product unit-price dispersion via box + strip plots, correlation and `Region × Product` revenue heatmaps, and interactive Plotly dashboards with dropdown filters, custom hover tooltips, and monthly scatter animations.

---

## Setup Instructions
1. **Navigate to the project directory:**
   ```bash
   cd interactive-sales-dashboard
   ```
2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the complete Python pipeline (`dashboard.py`):**
   ```bash
   python dashboard.py
   ```
   This regenerates all Seaborn charts, Plotly HTML dashboards, `sales_dashboard_report.pdf`, and `dashboard_demo.gif`.
4. **Execute or open the 7-day Jupyter Notebook (`dashboard.ipynb`):**
   ```bash
   python -m nbconvert --to notebook --execute --inplace dashboard.ipynb
   ```
   *(Or open `dashboard.ipynb` in JupyterLab / VS Code and click **Run All**.)*
5. **Open the Interactive Dashboard:**
   Open [visualizations/interactive_dashboard.html](visualizations/interactive_dashboard.html) in any modern web browser for full interactive filtering, hover tooltips, Treemap drill-down, and monthly animation controls.

---

## Code Structure
```text
interactive-sales-dashboard/
├── dashboard.py                                       # Modular CLI pipeline (data, Seaborn, Plotly, PDF, GIF)
├── dashboard.ipynb                                    # Executed 7-day step-by-step Jupyter notebook
├── sales_data.csv                                     # Source dataset (100 orders, Jan–Apr 2024)
├── requirements.txt                                   # pandas, seaborn, plotly, scipy, pillow, nbconvert
├── sales_dashboard_report.pdf                         # Branded 4-page executive PDF report
├── dashboard_demo.gif                                 # Animated walkthrough of filter views & Seaborn charts
├── visualizations/
│   ├── 01_seaborn_basics.png                          # Day 1: Product revenue bar & 7-day rolling trend
│   ├── 02_statistical_distributions.png               # Day 2: Unit price boxplot & segment violin plot
│   ├── 03_correlation_and_region_heatmaps.png         # Day 3: Pearson correlation & Region×Product heatmaps
│   ├── 04_seaborn_2x2_dashboard.png                   # Day 4: Coordinated 2×2 executive Seaborn dashboard
│   ├── 05_plotly_sales_trend_dropdown.html            # Day 5: Interactive sales trend with product dropdown
│   ├── 06_plotly_animated_scatter.html                # Day 5: Monthly Price vs. Sales animated bubble plot
│   └── interactive_dashboard.html                     # Day 6: Integrated multi-panel interactive HTML dashboard
└── README.md                                          # Project documentation & visualization guide
```

---

## Visual Documentation & Dashboard Guide

### Interactive Walkthrough Demo
![Interactive Sales Dashboard Demo](dashboard_demo.gif)

### Visualization Guide & Analytical Interpretation

| # | Visualization | Chart Type | Key Analytical Interpretation |
|---|---|---|---|
| **1** | **Day 1 — Seaborn Basics** (`01_seaborn_basics.png`) | Bar Plot + Dual Line Plot | **Laptops** lead total revenue at **₹38.9L** (31.5% of ₹123.7L total), followed by **Tablets** (₹28.8L) and **Phones** (₹28.6L). The 7-day rolling average highlights a mid-February trough followed by a sharp March rebound. |
| **2** | **Day 2 — Statistical Distributions** (`02_statistical_distributions.png`) | Box + Strip Plot & Violin Plot | Unit prices span ₹1.3K–₹49.9K; **Headphones** (₹30,895) and **Laptops** (₹30,786) carry the highest median unit prices. Customer segments separate cleanly with **Kruskal-Wallis p = 5.54e-20**, showing VIP orders (`n=26`, mean ₹2.7L) drive high-value volume. |
| **3** | **Day 3 — Heatmaps & Correlations** (`03_correlation_and_region_heatmaps.png`) | Masked Correlation Matrix & Pivot Heatmap | **Quantity** (`r = 0.69`) and **Price** (`r = 0.65`) strongly drive `Total_Sales` while remaining uncorrelated with each other (`r = 0.01`). **North × Laptop** (₹18.0L) and **South × Phone** (₹14.7L) are the highest-performing cells, whereas **West** trails across categories. |
| **4** | **Day 4 — 2×2 Executive Dashboard** (`04_seaborn_2x2_dashboard.png`) | Multi-Plot Grid (Bar, H-Bar, Box+Strip, Heatmap) | Synthesizes monthly seasonality (March peak: **₹44.9L**, 31 orders), product rankings, segment spend spreads, and regional performance under a unified navy/teal/indigo theme. |
| **5** | **Day 5 — Interactive Trend & Animation** (`05_plotly_sales_trend_dropdown.html`, `06_plotly_animated_scatter.html`) | Plotly Scatter/Line + Dropdown & Animated Bubble | Enables instant product isolation via the top-right dropdown menu, rich order-level hover details (`Customer_ID`, `Region`, `Quantity × Price`), and frame-by-frame monthly progression via `animation_frame="Month_Label"`. |
| **6** | **Day 6 — Integrated Dashboard** (`interactive_dashboard.html`) | Unified HTML + KPI Cards + Treemap + Subplots | Combines all interactive Plotly modules with a **Region → Customer Segment → Product** Treemap and side-by-side interactive box and regional revenue panels. |

#### Static Dashboard Preview
![Executive 2x2 Seaborn Dashboard](visualizations/04_seaborn_2x2_dashboard.png)
![Statistical Distributions](visualizations/02_statistical_distributions.png)
![Correlation and Region Heatmaps](visualizations/03_correlation_and_region_heatmaps.png)

---

## Technical Details
- **Data Architecture & Feature Engineering (`load_and_prepare_data`):**
  - Enforces strict schema validation (`REQUIRED_COLUMNS`), deduplication, datetime parsing, and floating-point arithmetic checks (`Quantity * Price == Total_Sales`).
  - Engineers `Month_Label`, `Day_of_Year`, `Rolling_7D_Sales` (7-order moving average), `Order_Size` (`Small 1-3`, `Medium 4-6`, `Bulk 7-9`), and quartile-aligned `Customer_Segment` (`Standard < ₹40K`, `Growth ₹40K–₹100K`, `Premium ₹100K–₹175K`, `VIP ≥ ₹175K`).
  - Uses ordered `pd.Categorical` types for `Product`, `Region`, and `Customer_Segment` so axis order and palette mappings stay identical across Seaborn and Plotly.
- **Statistical & Analytical Methods (`compute_summary_kpis`):**
  - Computes Pearson correlation matrices across numerical features (`Quantity`, `Price`, `Total_Sales`, `Month_Num`, `Day_of_Year`) and masks the redundant upper triangle (`np.triu`).
  - Runs non-parametric **Kruskal-Wallis H-tests** (`scipy.stats.kruskal`) to verify statistically significant spend separation across customer segments.
- **Visualization & Reporting Pipeline:**
  - **Static Layer:** Matplotlib (`Agg` headless backend) + Seaborn `0.13` with unified rcParams, custom INR Lakhs formatter (`format_inr_lakhs`), and `PdfPages` for the 4-page `sales_dashboard_report.pdf`.
  - **Interactive Layer:** Plotly `graph_objects` (`updatemenus` dropdowns, `customdata` hover templates, `make_subplots`) and `plotly.express` (`animation_frame`, `px.treemap`) bundled into a self-contained offline HTML dashboard.
  - **Demo Export:** `Pillow` stitches simulated dropdown-filter frames and Seaborn dashboard panels into `dashboard_demo.gif`.

---

## Testing Evidence
Automated data and artifact validation is built directly into the pipeline and [dashboard.ipynb](dashboard.ipynb) (Day 7 validation assertions):
- **Dataset Schema & Arithmetic Integrity:** Verifies `len(df) == 100`, zero missing values, zero duplicate rows, and zero `Total_Sales != Quantity * Price` discrepancies.
- **Statistical & Segment Checks:** Confirms all 4 customer segments (`Standard`, `Growth`, `Premium`, `VIP`) are populated and separated significantly (`Kruskal-Wallis p < 0.001`).
- **Artifact Completeness:** Verifies all exported files (`visualizations/*`, `sales_dashboard_report.pdf`, `dashboard_demo.gif`) exist and are non-empty.
