"""
JBS Research Apprenticeship Program - 
APNA BAZAAR - SUDHA DAIRY RETAIL ANALYSIS
Author: Renuka More
"""

# Standard library imports
import seaborn as sns
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd
import os
import warnings
warnings.filterwarnings("ignore")

# Used library imports
matplotlib.use("Agg")          # Non-interactive backend (no display needed)

# Create Output directory setup for csv tables and figures:
OUT_DIR = "outputs"
# Create output directory only if it doesn't exist
os.makedirs(OUT_DIR, exist_ok=True)


# STEP 1 – LOAD RAW DATA

# 1A : sales data

SALES_PATH = "data/Store_Sales_Data.xlsx"
sales_raw = pd.read_excel(SALES_PATH, sheet_name="Sheet3")

# as each invoice no. and customer code spans multiple product rows but only first row has the ID
# Data-cleaning: forward-fill invoice number and customer code
sales_raw["No"] = sales_raw["No"].ffill()
sales_raw["CustomerCode"] = sales_raw["CustomerCode"].ffill()

# Rename columns for clarity
sales = sales_raw.rename(columns={
    "No":                "InvoiceNo",
    "CustomerCode":      "CustomerCode",
    "Description":       "ProductName",
    "Sum of GrossValue": "Revenue",
    "Sum of Qty":        "Qty",
})

# sales.head()
# print(f"  Sales rows loaded   : {len(sales):,}")
# print(f"  Unique invoices     : {sales['InvoiceNo'].nunique():,}")
# print(f"  Unique customers    : {sales['CustomerCode'].nunique():,}")
# print(f"  Unique products     : {sales['ProductName'].nunique():,}")


# 1B :  Survey data
SURVEY_PATH = "data/Survey_Data.xlsx"

# Survey file has a 3-row merged header; we skip the first 3 rows and assign
survey_raw = pd.read_excel(SURVEY_PATH, sheet_name="Sheet1", header=None)
survey_data = survey_raw.iloc[3:].copy().reset_index(drop=True)

# flat column names manually, then parse encoded responses.
SURVEY_COLS = [
    "SNo", "Date", "BillNo",
    "Gender_Female", "Gender_Male",
    "ProdVarSat_High", "ProdVarSat_Medium", "ProdVarSat_Low",
    "PriceSat_High",  "PriceSat_Medium",  "PriceSat_Low",
    "TimeInStore_Under5min", "TimeInStore_5to10min", "TimeInStore_Over10min",
    "AssistNeeded_Yes", "AssistNeeded_No",
    "BasketSize_1to2", "BasketSize_3to5", "BasketSize_Over6",
    "PayMode_Cash", "PayMode_Mobile", "PayMode_DCS",
    "Mood_Comment", "Mood_Comment2",
]
survey_data.columns = SURVEY_COLS
# print(f"\n Survey rows loaded  : {len(survey_data):,}")

# STEP 2 – DATA CLEANING & FEATURE ENGINEERING

# 1) Customer type classification -
# CustomerCode = 'BAND0001' -> Non-Dairy walk-in customer
# Any other code (3-digit ID)  -> Dairy Entrepreneur (member)

sales["CustomerType"] = sales["CustomerCode"].apply(  # apply - row-wise to 'CustomerCode'
    # strip - remove leading/trailing spaces, upper - case-insensitive match
    lambda code: "Non-Dairy" if str(code).strip().upper() == "BAND0001"
                 else "Dairy Entrepreneur"
)

# 2) Product category classification -
# used product name column keywords to classify into 5 categories: Staples, FMCG Non-Food, Snacks & Beverages, Dairy, Other FMCG
STAPLES_KWS = [
    "GHEE", "SUGAR", "SALT", "DAL", "RICE", "ATTA", "FLOUR",
    "OIL", "TEA", "MAIDA", "POHA", "SOOJI", "SUJI", "BESAN",
    "MASALA", "MIRCHI", "CHILLI", "HALDI", "TURMERIC",
    "MOONG", "TOOR", "TUR", "URAD", "MUSTARD",
    "CASHEW", "BADAM", "ALMOND", "DATES", "KISHMISH",
    "MAKHANA", "PISTACHIO", "KHAREK",
    "JAGGERY", "GUD", "WHEAT", "SUVA", "CATTLE",
    "RAJMA", "CHANA", "SESAME", "TILL",
    "JEERA", "DHANA", "CORIANDER", "AJWAIN",
    "METHI", "HING", "ELAICHI", "PEPPER",
    "KHASKHAS", "SAUNF", "BASMATI",
    "COCONUT", "PAPAD", "PICKLE",
    "NOODLES", "MAGGI", "KETCHUP"
]

FMCG_NF_KWS = [
    "SHAMPOO", "HAIR OIL", "HAIROIL", "SOAP",
    "DETERGENT", "TOOTHPASTE", "TPASTE",
    "TOOTHBRUSH", "BRUSH", "CREAM", "LOTION",
    "POWDER", "PADS", "NAPKIN", "PHENYL",
    "SURF", "ARIEL", "GHADI", "RIN", "TIDE",
    "WASHING", "DISH", "SCRUBBER", "VIM",
    "DETTOL", "LIZOL", "HARPIC", "BLEACH",
    "PAMPERS", "DIAPER", "MOSQUITO", "HIT",
    "SHAVING", "SANITARY", "BLADE",
    "AGARBATTI", "DHOOP", "MATCHBOX",
    "VAPORUB", "ENO", "CLEANER",
    "HAIR COLOUR", "FACEWASH",
    "GILLETTE", "COLGATE", "CLOSEUP"
]

SNACK_BEV_KWS = [
    "BISCUIT", "KITKAT", "KIT KAT", "CHOCOLATE",
    "CANDY", "CHIPS", "WAFERS", "NACHOS",
    "NAMKEEN", "SNACK", "SEV", "BHUJIYA",
    "CHEVDO", "CHEVDA", "GANTHIYA",
    "KHAKHRA", "PAPDI", "BHAKHARWADI",
    "CHIKKI", "COOKIE",
    "COCA", "PEPSI", "SPRITE", "DRINK",
    "JUICE", "FROOTI", "MAAZA", "CRUSH",
    "LAYS", "KURKURE", "BALAJI",
    "BRITANNIA", "PARLE", "MARIE",
    "GOOD DAY", "GOODDAY", "BOURBON",
    "OREO", "MONACO", "KRACKJACK",
    "MUNCH", "PERK", "5STAR",
    "FUSE", "MILKY BAR", "RUSK"
]

DAIRY_KWS = [
    "MILK", "CURD", "PANEER", "BUTTER",
    "CHEESE", "DAHI", "LASSI",
    "BUTTERMILK", "CHAAS",
    "SUDHA", "DAIRY"
]


def categorize_product(desc: str) -> str:
    d = str(desc).upper()  # for case-insensitive matching
    if any(k in d for k in STAPLES_KWS):
        return "Staples"
    if any(k in d for k in FMCG_NF_KWS):
        return "FMCG Non-Food"
    if any(k in d for k in SNACK_BEV_KWS):
        return "Snacks & Beverages"
    if any(k in d for k in DAIRY_KWS):
        return "Dairy"
    return "Other FMCG"


sales["Category"] = sales["ProductName"].apply(categorize_product)

# print(f"  Categories assigned (unique products = {sales['ProductName'].nunique()})")

# 3) Survey feature parsing -
# instead of multiple Y/N columns, we create categorical columns
# For example, Gender is encoded as two columns "Gender_Female" and "Gender_Male" with Y/N values
# We convert this into a single "Gender" column with values "Female", "Male", or "Unknown"


def is_checked(val) -> bool:
    if pd.isna(val):
        return False
    return str(val).strip().lower() in ["y", "yes", "1", "high", "h"]


survey_data["Gender"] = survey_data.apply(
    lambda r: "Female" if is_checked(r["Gender_Female"])
              else ("Male" if is_checked(r["Gender_Male"]) else "Unknown"), axis=1
)
survey_data["TimeInStore"] = survey_data.apply(
    lambda r: "<5 min" if is_checked(r["TimeInStore_Under5min"])
              else ("5-10 min" if is_checked(r["TimeInStore_5to10min"])
                    else (">10 min" if is_checked(r["TimeInStore_Over10min"]) else "Unknown")),
    axis=1
)
survey_data["BasketSize"] = survey_data.apply(
    lambda r: "1-2 items" if is_checked(r["BasketSize_1to2"])
              else ("3-5 items" if is_checked(r["BasketSize_3to5"])
                    else (">6 items" if is_checked(r["BasketSize_Over6"]) else "Unknown")),
    axis=1
)
survey_data["PayMode"] = survey_data.apply(
    lambda r: "Cash" if is_checked(r["PayMode_Cash"])
              else ("Mobile" if is_checked(r["PayMode_Mobile"])
                    else ("DCS" if is_checked(r["PayMode_DCS"]) else "Unknown")),
    axis=1
)

# print("  Survey features parsed: Gender, TimeInStore, BasketSize, PayMode")

# 4) Merge sales and survey datasets -
# Aggregation: sum revenue, count items per invoice

survey_data["BillNo"] = survey_data["BillNo"].astype(
    str).str.strip()  # clean survey bill numbers for matching

# as each invoice have multiple rows of Products, i.e. 1 customer can buy multiple products in one invoice
inv_summary = (
    sales.groupby(["InvoiceNo", "CustomerType"])
         .agg(InvRevenue=("Revenue", "sum"),  # total revenue per invoice
              # total number of items per invoice
              InvItems=("ProductName", "count"))
         .reset_index()
)
inv_summary["InvoiceNo"] = inv_summary["InvoiceNo"].astype(
    str).str.strip()  # clean invoice numbers for matching

# inv_summary.head()

# Keep only useful columns actually used later
sales = sales[[
    "InvoiceNo",
    "CustomerCode",
    "ProductName",
    "Revenue",
    "Qty",
    "CustomerType",
    "Category"
]].copy()

# Keep only columns needed later in analysis
survey_data = survey_data[[
    "SNo",
    "Date",
    "BillNo",
    "Gender",
    "TimeInStore",
    "BasketSize",
    "PayMode"
]].copy()

# sales.head()
# survey_data.head()

# Join key: InvoiceNo (sales)= BillNo (survey)
merged = survey_data.merge(
    inv_summary,
    left_on="BillNo", right_on="InvoiceNo",
    how="left"
)
# merged.head()

# 5) Export cleaned datasets to csv  -

sales.to_csv(f"{OUT_DIR}/cleaned_sales_data.csv", index=False)
survey_data.to_csv(f"{OUT_DIR}/cleaned_survey_data.csv", index=False)
merged.to_csv(f"{OUT_DIR}/cleaned_merged_data.csv", index=False)

# STEP 3 – ANALYSIS & VISUALISATIONS

# 1) Asthetics and styling for visualisations -
# Colour palette (AI generated)
PALETTE = {
    "green_dark":   "#1B5E20",
    "green_mid":    "#388E3C",
    "green_light":  "#81C784",
    "amber":        "#F57F17",
    "amber_light":  "#FFD54F",
    "coral":        "#E64A19",
    "blue":         "#1565C0",
    "teal":         "#00695C",
    "bg":           "#FAFAFA",
    "text":         "#212121",
}
CAT_COLORS = [PALETTE["green_dark"], PALETTE["green_mid"],
              # for 5 categories of products
              PALETTE["amber"], PALETTE["coral"], PALETTE["teal"]]
GENDER_COLORS = [PALETTE["coral"], PALETTE["blue"]]  # for Female and Male
# for Dairy Entrepreneur and Non-Dairy customers
CT_COLORS = [PALETTE["green_dark"], PALETTE["amber"]]

# Set global matplotlib style for consistency
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "axes.facecolor":    PALETTE["bg"],
    "figure.facecolor":  PALETTE["bg"],
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "grid.color":        "#CCCCCC",
})

# all generated figures are saved in the output directory using a function


def save_fig(fig, name: str):
    path = os.path.join(OUT_DIR, name)
    # dpi - resolution, bbox_inches - tight layout
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)  # close the figure to free memory
    print(f"Saved: {name}\n")
    return path

# 3A :   Product Category Revenue -


# aggregate revenue by category and sort descending
cat_rev = (sales.groupby("Category")["Revenue"].sum()
           .sort_values(ascending=False).reset_index())
# calculate percentage share of each product category
cat_rev["pct"] = cat_rev["Revenue"] / cat_rev["Revenue"].sum() * 100

# 2-panel visualisation: left - pie chart for revenue % share, right - horizontal bar chart for absolute revenue
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
# Overall title for the figure
fig.suptitle("Product Category Performance", fontsize=16, fontweight="bold",
             color=PALETTE["text"])

# Pie
wedges, texts, autotexts = axes[0].pie(  # autotexts - percentage labels on pie slices, wedges - the pie slices, texts - category labels
    # autopct - format for percentage labels
    cat_rev["Revenue"], labels=None, autopct="%1.1f%%",
    # startangle - rotate the pie for better aesthetics
    colors=CAT_COLORS, startangle=140,
    # pctdistance - position of percentage labels (0.78 means 78% of the radius from the center
    wedgeprops={"edgecolor": "white", "linewidth": 2}, pctdistance=0.78
)
for at in autotexts:
    at.set(fontsize=11, fontweight="bold", color="white")
axes[0].legend(cat_rev["Category"], loc="lower left", fontsize=10,
               framealpha=0.8)  # legend - category labels with colors, loc - position of legend, framealpha - transparency of legend background
axes[0].set_title("Revenue Share by Category", fontsize=13, pad=10)

# Bar
bars = axes[1].barh(cat_rev["Category"][::-1], cat_rev["Revenue"][::-1],  # reverse the order (highest revenue on top)
                    color=CAT_COLORS[::-1], edgecolor="white")

for bar, val in zip(bars, cat_rev["Revenue"][::-1]):
    axes[1].text(bar.get_width() + 5000, bar.get_y() + bar.get_height() / 2,  # position text to bit to the right and center of bar
                 # format revenue in lakhs with 1 decimal place, va - vertical alignment
                 f"₹{val/1e5:.1f}L", va="center", fontsize=10,
                 color=PALETTE["text"])

axes[1].set_xlabel("Revenue (₹)", fontsize=11)
axes[1].set_title("Revenue by Category (₹)", fontsize=13)
# set x-axis limit to 0.2 more than max revenue
axes[1].set_xlim(0, cat_rev["Revenue"].max() * 1.2)

plt.tight_layout()  # adjust layout to prevent overlap of titles and labels
save_fig(fig, "fig1_category_revenue.png")

# 3B : Dairy vs Non-Dairy – Total Revenue, Total unique Invoices, Avg Basket Value comparison -
ct_agg = (sales.groupby("CustomerType")
               .agg(Revenue=("Revenue", "sum"),
                    Invoices=("InvoiceNo", "nunique"))
               .reset_index())
ct_agg["AvgBasket"] = ct_agg["Revenue"] / ct_agg["Invoices"]

# 3-panels :
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Dairy vs Non-Dairy Customer Comparison", fontsize=16,
             fontweight="bold", color=PALETTE["text"])

metrics = [("Revenue",   "Total Revenue (₹)", "₹{:.0f}"),
           ("Invoices",  "Number of Invoices", "{:.0f}"),
           ("AvgBasket", "Avg Basket Value (₹)", "₹{:.0f}")]

for ax, (col, title, fmt) in zip(axes, metrics):
    bars = ax.bar(ct_agg["CustomerType"], ct_agg[col],
                  color=CT_COLORS, edgecolor="white", width=0.5)
    for bar, val in zip(bars, ct_agg[col]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                # position text slightly above the bar
                bar.get_height() * 1.02, fmt.format(val),
                ha="center", fontsize=11, fontweight="bold",
                color=PALETTE["text"])
    ax.set_title(title, fontsize=12)
    ax.set_ylim(0, ct_agg[col].max() * 1.25)
    # rotate x-axis labels slightly for better readability
    ax.tick_params(axis="x", rotation=10)

plt.tight_layout()
save_fig(fig, "fig2_dairy_vs_nondairy.png")

# 3C : Category breakdown by Customer Type
cat_ct = (sales.groupby(["CustomerType", "Category"])["Revenue"]
               .sum().unstack(fill_value=0))  # unstack - pivot category to columns

fig, ax = plt.subplots(figsize=(12, 6))

# .T - transpose to have categories on x-axis and customer types as bars
cat_ct.T.plot(kind="bar", ax=ax, color=CT_COLORS, edgecolor="white",
              width=0.7)

ax.set_title("Category Revenue by Customer Type", fontsize=14,
             fontweight="bold", color=PALETTE["text"])
ax.set_xlabel("Category", fontsize=12)
ax.set_ylabel("Revenue (₹)", fontsize=12)
ax.legend(title="Customer Type", fontsize=11)
ax.tick_params(axis="x", rotation=20)

for bars in ax.containers:
    ax.bar_label(bars, fmt="₹%.0f", fontsize=8, padding=3)

plt.tight_layout()
save_fig(fig, "fig3_category_by_customer_type.png")

# 3D : Top 15 Products by Revenue -
top15 = (sales.groupby("ProductName")["Revenue"].sum()
         # head(15) - top 15 products by revenue
              .sort_values(ascending=False).head(15).reset_index())

fig, ax = plt.subplots(figsize=(12, 7))

bars = ax.barh(top15["ProductName"][::-1], top15["Revenue"][::-1],
               color=PALETTE["green_mid"])

for bar, val in zip(bars, top15["Revenue"][::-1]):
    ax.text(bar.get_width() + 800, bar.get_y() + bar.get_height() / 2,
            f"₹{val:,.0f}", va="center", fontsize=9)

ax.set_title("Top 15 Products by Revenue", fontsize=14, fontweight="bold",
             color=PALETTE["text"])
ax.set_xlabel("Revenue (₹)", fontsize=12)
ax.set_xlim(0, top15["Revenue"].max() * 1.25)

plt.tight_layout()
save_fig(fig, "fig4_top15_products.png")

# 3E : Gender Analysis – 3-panel
gender_df = merged[merged["Gender"].isin(["Female", "Male"])]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle("Gender-Based Behaviour Analysis", fontsize=16,
             fontweight="bold", color=PALETTE["text"])

# 1) Share of visits
g_count = gender_df["Gender"].value_counts()

axes[0].pie(g_count, labels=g_count.index, colors=GENDER_COLORS,
            autopct="%1.1f%%", startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 2})

axes[0].set_title("Visit Share by Gender", fontsize=12)

# 2) Payment mode
pay_gender = gender_df.groupby(
    ["Gender", "PayMode"]).size().unstack(fill_value=0)
pay_gender = pay_gender[["Cash", "Mobile", "DCS"]
                        ] if "DCS" in pay_gender else pay_gender
pay_gender.T.plot(kind="bar", ax=axes[1], color=GENDER_COLORS, width=0.7,
                  edgecolor="white")

axes[1].set_title("Payment Mode by Gender", fontsize=12)
axes[1].tick_params(axis="x", rotation=0)
axes[1].legend(fontsize=10)

# 3) Time in store
time_gender = gender_df.groupby(
    ["Gender", "TimeInStore"]).size().unstack(fill_value=0)
order = ["<5 min", "5-10 min", ">10 min"]
time_gender = time_gender.reindex(
    columns=[c for c in order if c in time_gender.columns])
time_gender.T.plot(kind="bar", ax=axes[2], color=GENDER_COLORS, width=0.7,
                   edgecolor="white")

axes[2].set_title("Time Spent In-Store by Gender", fontsize=12)
axes[2].tick_params(axis="x", rotation=0)
axes[2].legend(fontsize=10)

plt.tight_layout()
save_fig(fig, "fig5_gender_analysis.png")

# 3F : Payment mode by Customer Type
pay_ct = merged[merged["CustomerType"].notna()].groupby(
    ["CustomerType", "PayMode"]).size().unstack(fill_value=0)
pay_ct = pay_ct[["Cash", "Mobile", "DCS"]]

fig, ax = plt.subplots(figsize=(10, 5))

pay_ct.T.plot(kind="bar", ax=ax, color=CT_COLORS, width=0.6, edgecolor="white")

ax.set_title("Payment Mode: Dairy vs Non-Dairy Customers", fontsize=14,
             fontweight="bold", color=PALETTE["text"])
ax.set_xlabel("Payment Mode", fontsize=12)
ax.set_ylabel("Number of Transactions", fontsize=12)
ax.tick_params(axis="x", rotation=0)
ax.legend(title="Customer Type", fontsize=11)

for bars in ax.containers:
    ax.bar_label(bars, fontsize=9, padding=3)

plt.tight_layout()
save_fig(fig, "fig6_payment_mode_customer_type.png")

# 3G : Basket size distribution
basket_ct = merged[merged["CustomerType"].notna()].groupby(
    ["CustomerType", "BasketSize"]).size().unstack(fill_value=0)
order_b = ["1-2 items", "3-5 items", ">6 items"]
basket_ct = basket_ct.reindex(
    columns=[c for c in order_b if c in basket_ct.columns])

fig, ax = plt.subplots(figsize=(10, 5))

basket_ct.T.plot(kind="bar", ax=ax, color=CT_COLORS,
                 width=0.6, edgecolor="white")

ax.set_title("Basket Size: Dairy vs Non-Dairy Customers", fontsize=14,
             fontweight="bold", color=PALETTE["text"])
ax.set_xlabel("Basket Size", fontsize=12)
ax.set_ylabel("Count", fontsize=12)
ax.tick_params(axis="x", rotation=0)
ax.legend(title="Customer Type", fontsize=11)

for bars in ax.containers:
    ax.bar_label(bars, fontsize=9, padding=3)

plt.tight_layout()
save_fig(fig, "fig7_basket_size.png")

# 3H : FMCG Non-Food deep dive - Top 10 products by revenue in this category
fmcg_nf = sales[sales["Category"] == "FMCG Non-Food"]
top_fmcg = (fmcg_nf.groupby("ProductName")["Revenue"].sum()
                   .sort_values(ascending=False).head(10).reset_index())

fig, ax = plt.subplots(figsize=(12, 6))

bars = ax.barh(top_fmcg["ProductName"][::-1], top_fmcg["Revenue"][::-1],
               color=PALETTE["amber"])
for bar, val in zip(bars, top_fmcg["Revenue"][::-1]):
    ax.text(bar.get_width() + 30, bar.get_y() + bar.get_height() / 2,
            f"₹{val:,.0f}", va="center", fontsize=9)

ax.set_title("Top 10 FMCG Non-Food Products by Revenue", fontsize=14,
             fontweight="bold", color=PALETTE["text"])
ax.set_xlabel("Revenue (₹)", fontsize=12)

plt.tight_layout()
save_fig(fig, "fig8_fmcg_nonfood_top10.png")

# STEP 4 – EXPORT SUMMARY TABLES AS CSV -

# Overall KPIs
total_rev = sales["Revenue"].sum()  # total revenue across all sales
# total unique invoices (transactions)
total_inv = sales["InvoiceNo"].nunique()
avg_basket = total_rev / total_inv  # average revenue per invoice (basket)
total_cust = sales["CustomerCode"].nunique()  # total unique customers

# Table 1: Category summary
cat_summary = (
    sales.groupby("Category")
         .agg(Revenue=("Revenue", "sum"),
              Quantity=("Qty", "sum"),
              Invoices=("InvoiceNo", "nunique"),
              UniqueProducts=("ProductName", "nunique"))
         .reset_index()
)
# rounded to 2 decimal places
cat_summary["Revenue_pct"] = (
    cat_summary["Revenue"] / total_rev * 100).round(2)
cat_summary["AvgRevPerInv"] = (
    cat_summary["Revenue"] / cat_summary["Invoices"]).round(2)
cat_summary = cat_summary.sort_values("Revenue", ascending=False)

cat_summary.to_csv(f"{OUT_DIR}/table1_category_summary.csv", index=False)

print("table1_category_summary.csv \n")

# Table 2: Customer type comparison
ct_summary = (
    sales.groupby("CustomerType")
         .agg(Revenue=("Revenue", "sum"),
              Invoices=("InvoiceNo", "nunique"),
              UniqueCustomers=("CustomerCode", "nunique"),
              Items=("ProductName", "count"))
         .reset_index()
)
ct_summary["AvgBasket"] = (ct_summary["Revenue"] /
                           ct_summary["Invoices"]).round(2)
ct_summary["AvgItemsPerInv"] = (
    ct_summary["Items"] / ct_summary["Invoices"]).round(2)

ct_summary.to_csv(f"{OUT_DIR}/table2_customer_type_summary.csv", index=False)

print("table2_customer_type_summary.csv \n")

# Table 3: Top 20 products
top20 = (sales.groupby("ProductName")
              .agg(Revenue=("Revenue", "sum"),
                   Qty=("Qty", "sum"),
                   Category=("Category", "first"))
              .sort_values("Revenue", ascending=False)
              .head(20).reset_index())

top20.to_csv(f"{OUT_DIR}/table3_top20_products.csv", index=False)

print("table3_top20_products.csv \n")

# Table 4: Survey summary -
survey_summary = pd.DataFrame({
    "Metric": ["Total Respondents", "Female", "Male",
               "Avg Basket (₹)", "Cash Payments", "Mobile Payments",
               "DCS Payments", "Time < 5 min", "Time 5-10 min",
               "Basket 1-2 items", "Basket 3-5 items", "Basket >6 items"],
    "Value": [
        len(merged),
        (merged["Gender"] == "Female").sum(),
        (merged["Gender"] == "Male").sum(),
        # avg basket value from survey respondents
        round(merged["InvRevenue"].mean(), 2),
        (merged["PayMode"] == "Cash").sum(),
        (merged["PayMode"] == "Mobile").sum(),
        (merged["PayMode"] == "DCS").sum(),
        (merged["TimeInStore"] == "<5 min").sum(),
        (merged["TimeInStore"] == "5-10 min").sum(),
        (merged["BasketSize"] == "1-2 items").sum(),
        (merged["BasketSize"] == "3-5 items").sum(),
        (merged["BasketSize"] == ">6 items").sum(),
    ]
})

survey_summary.to_csv(f"{OUT_DIR}/table4_survey_summary.csv", index=False)

print("table4_survey_summary.csv \n")

# Completed -
print("Analysis complete.  All outputs saved to:", OUT_DIR)
