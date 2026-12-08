"""
Step 1: Exploratory Data Analysis (EDA)
Simple, easy-to-explain script for inspecting cropdataset.csv before modeling.
"""

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Saves plots as image files without opening pop-up windows
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# STEP 1: Load the raw dataset and inspect basic details
# ------------------------------------------------------------
df = pd.read_csv("cropdataset.csv")

print("1. DATASET SHAPE:", df.shape)
print("   Rows:", df.shape[0], "| Columns:", df.shape[1])

print("\n2. SEASONS IN DATASET:")
print(df["Season"].value_counts())

print("\n3. YEAR RANGE:")
print("   From:", df["Year"].min(), "To:", df["Year"].max())
print("   Total unique years:", df["Year"].nunique())


# ------------------------------------------------------------
# STEP 2: Check for duplicate rows and invalid values
# ------------------------------------------------------------
print("\n4. DUPLICATE ROWS:", df.duplicated().sum())

# Extract starting year as a number (e.g., "1966-67" -> 1966)
df["Year_Start"] = df["Year"].str[:4].astype(int)

# Separate individual crops from combined/aggregate columns
aggregate_crops = [
    "Cereals",
    "Nutri/Coarse Cereals",
    "Shree Anna /Nutri Cereals",
    "Other Pulses",
    "Total Food Grains",
    "Total Oil Seeds",
    "Total Pulses",
    "Jute & Mesta",
]

all_crops = sorted({
    col.rsplit("-", 1)[0]
    for col in df.columns
    if col.endswith(("-Area", "-Production", "-Yield"))
})

individual_crops = [c for c in all_crops if c not in aggregate_crops]

print("\n5. CROP COUNTS:")
print("   Total crop groups:", len(all_crops))
print("   Aggregate categories (to exclude later):", len(aggregate_crops))
print("   Individual crops:", len(individual_crops))


# ------------------------------------------------------------
# STEP 3: Check annual ("Total" season) data and missing values
# ------------------------------------------------------------
annual = df[df["Season"] == "Total"].sort_values("Year_Start").copy()

missing_summary = []
crop_stats = []

for crop in individual_crops:
    area_col = f"{crop}-Area"
    prod_col = f"{crop}-Production"
    yield_col = f"{crop}-Yield"

    valid_years = annual[yield_col].notna().sum()
    missing_years = annual[yield_col].isna().sum()

    missing_summary.append({
        "Crop": crop,
        "Valid_Years": valid_years,
        "Missing_Years": missing_years,
    })

    crop_stats.append({
        "Crop": crop,
        "Min_Yield": round(annual[yield_col].min(), 1),
        "Avg_Yield": round(annual[yield_col].mean(), 1),
        "Max_Yield": round(annual[yield_col].max(), 1),
        "Avg_Area": round(annual[area_col].mean(), 1),
        "Avg_Production": round(annual[prod_col].mean(), 1),
    })

missing_df = pd.DataFrame(missing_summary)
stats_df = pd.DataFrame(crop_stats)

print("\n6. CROPS WITH MISSING YEARS (in Total season):")
crops_with_nulls = missing_df[missing_df["Missing_Years"] > 0]
print(crops_with_nulls.to_string(index=False))

# Check if there are any negative values
negative_count = 0
for crop in individual_crops:
    for metric in ["Area", "Production", "Yield"]:
        negative_count += (annual[f"{crop}-{metric}"] < 0).sum()
print("\n7. NEGATIVE VALUES IN ANNUAL DATA:", int(negative_count))

print("\n8. SUMMARY STATISTICS PER CROP (Annual Total):")
print(stats_df.sort_values("Avg_Yield", ascending=False).to_string(index=False))


# ------------------------------------------------------------
# STEP 4: Save simple charts for project explanation / report
# ------------------------------------------------------------
os.makedirs("eda_plots", exist_ok=True)

# Chart 1: Yield trends for major crops over time
plt.figure(figsize=(10, 5))
for crop in ["Rice", "Wheat", "Maize", "Groundnut", "Cotton"]:
    plt.plot(annual["Year_Start"], annual[f"{crop}-Yield"], label=crop, linewidth=2)
plt.title("Yield Trend Over Time (1966-2025)")
plt.xlabel("Year")
plt.ylabel("Yield (kg/ha)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("eda_plots/1_yield_trends.png", dpi=150)
plt.close()

# Chart 2: Data availability (valid years per crop)
plt.figure(figsize=(10, 7))
sorted_missing = missing_df.sort_values("Valid_Years")
plt.barh(sorted_missing["Crop"], sorted_missing["Valid_Years"], color="teal")
plt.title("Available Years of Data per Crop (Out of 60 Years)")
plt.xlabel("Number of Valid Years")
plt.xlim(0, 65)
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("eda_plots/2_available_years.png", dpi=150)
plt.close()

# Chart 3: Average Yield comparison (shows Sugarcane vs other crops scale)
plt.figure(figsize=(10, 7))
sorted_stats = stats_df.sort_values("Avg_Yield")
plt.barh(sorted_stats["Crop"], sorted_stats["Avg_Yield"], color="darkorange")
plt.title("Average Yield by Crop (1966-2025)")
plt.xlabel("Average Yield (kg/ha)")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("eda_plots/3_average_yield_comparison.png", dpi=150)
plt.close()

print("\n9. PLOTS SAVED TO 'eda_plots/' FOLDER:")
print("   - eda_plots/1_yield_trends.png")
print("   - eda_plots/2_available_years.png")
print("   - eda_plots/3_average_yield_comparison.png")
