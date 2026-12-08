"""
Step 2: Data Preparation & Cleaning
Converts raw wide cropdataset.csv into a clean, modeling-ready table (clean_crop_data.csv).
"""

import pandas as pd


# ------------------------------------------------------------
# STEP 1: Load raw dataset and keep annual ("Total") records
# ------------------------------------------------------------
df = pd.read_csv("cropdataset.csv")

# Keep only annual Total records
annual = df[df["Season"].str.strip().str.lower() == "total"].copy()

# Extract starting year as an integer (e.g., "1966-67" -> 1966)
annual["Year_Start"] = annual["Year"].str[:4].astype(int)


# ------------------------------------------------------------
# STEP 2: Keep only the 26 individual crops (exclude aggregates)
# ------------------------------------------------------------
aggregate_crops = {
    "Cereals",
    "Nutri/Coarse Cereals",
    "Shree Anna /Nutri Cereals",
    "Other Pulses",
    "Total Food Grains",
    "Total Oil Seeds",
    "Total Pulses",
    "Jute & Mesta",
}

all_crops = sorted({
    col.rsplit("-", 1)[0]
    for col in annual.columns
    if col.endswith(("-Area", "-Production", "-Yield"))
})

individual_crops = [c for c in all_crops if c not in aggregate_crops]


# ------------------------------------------------------------
# STEP 3: Reshape from wide format to long format
# ------------------------------------------------------------
crop_tables = []

for crop in individual_crops:
    temp = pd.DataFrame({
        "Year": annual["Year"],
        "Year_Start": annual["Year_Start"],
        "Crop": crop,
        "Area": annual[f"{crop}-Area"],
        "Production": annual[f"{crop}-Production"],
        "Yield": annual[f"{crop}-Yield"],
    })
    crop_tables.append(temp)

clean_df = pd.concat(crop_tables, ignore_index=True)


# ------------------------------------------------------------
# STEP 4: Remove missing early years and sort chronologically
# ------------------------------------------------------------
rows_before = len(clean_df)
clean_df = clean_df.dropna(subset=["Area", "Production", "Yield"]).copy()
rows_dropped = rows_before - len(clean_df)

clean_df = clean_df.sort_values(["Crop", "Year_Start"]).reset_index(drop=True)


# ------------------------------------------------------------
# STEP 5: Final validation checks before saving
# ------------------------------------------------------------
assert clean_df.isnull().sum().sum() == 0, "Found unexpected missing values!"
assert clean_df.duplicated(subset=["Crop", "Year_Start"]).sum() == 0, "Found duplicate rows!"

# Verify every crop has continuous years (no 2+ year gaps after dropna)
year_gaps = clean_df.groupby("Crop")["Year_Start"].diff().dropna()
assert (year_gaps == 1).all(), "Found a gap in years for one or more crops!"

clean_df.to_csv("clean_crop_data.csv", index=False)

print("Data preparation completed successfully!")
print(f"Raw annual rows (26 crops x 60 years): {rows_before}")
print(f"Dropped missing early rows (1966-1975): {rows_dropped}")
print(f"Final clean dataset shape: {clean_df.shape}")
print(f"Total individual crops: {clean_df['Crop'].nunique()}")
print("\nFirst 10 rows of clean_crop_data.csv:")
print(clean_df.head(10).to_string(index=False))
