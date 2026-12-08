"""
Step 4: Interactive Crop Prediction Script
Loads clean_crop_data.csv and crop_models.pkl, asks the user for a crop and year,
and predicts Yield and Production (step-by-step for future years).
"""

import joblib
import pandas as pd


FEATURES = ["Diff_Last_Year", "Gap_From_3Yr_Avg"]


def forecast_target(
    crop_df: pd.DataFrame, target_col: str, model, target_year: int
) -> tuple[float, int]:
    """Predict target_col for target_year using recursive 1-year steps if needed."""
    history = crop_df[crop_df["Year_Start"] < target_year].sort_values("Year_Start")

    if len(history) < 3:
        raise ValueError("Need at least 3 prior years of data to make a prediction.")

    values = history[target_col].tolist()
    current_year = int(history["Year_Start"].iloc[-1])
    last_observed_year = current_year

    # Step forward 1 year at a time until we reach target_year
    while current_year < target_year:
        lag1 = values[-1]
        lag2 = values[-2]
        roll3 = sum(values[-3:]) / 3.0

        row = pd.DataFrame([{
            "Diff_Last_Year": lag1 - lag2,
            "Gap_From_3Yr_Avg": lag1 - roll3,
        }])

        predicted_change = model.predict(row[FEATURES])[0]
        next_value = max(0.0, lag1 + predicted_change)

        values.append(next_value)
        current_year += 1

    return values[-1], last_observed_year


def main() -> None:
    df = pd.read_csv("clean_crop_data.csv")
    models = joblib.load("crop_models.pkl")

    yield_models = models["yield_models"]
    production_models = models["production_models"]

    available_crops = sorted(df["Crop"].unique())
    print("Available crops:")
    print(", ".join(available_crops))

    crop_input = input("\nEnter crop name (e.g., Rice): ").strip()
    matched = [c for c in available_crops if c.lower() == crop_input.lower()]

    if not matched:
        print(f"Crop '{crop_input}' not found. Please choose from the list above.")
        return

    crop = matched[0]

    try:
        target_year = int(input("Enter prediction year (e.g., 2026): ").strip())
    except ValueError:
        print("Invalid year. Please enter a whole number like 2026.")
        return

    crop_df = df[df["Crop"] == crop].sort_values("Year_Start")

    try:
        pred_yield, last_year = forecast_target(
            crop_df, "Yield", yield_models[crop], target_year
        )
        pred_prod, _ = forecast_target(
            crop_df, "Production", production_models[crop], target_year
        )
    except ValueError as err:
        print(f"Cannot predict for {crop} in {target_year}: {err}")
        return

    last_row = crop_df[crop_df["Year_Start"] == last_year].iloc[0]

    print("\n===== CROP PREDICTION RESULTS =====")
    print(f"Crop:                 {crop}")
    print(f"Prediction Year:      {target_year}")
    print(f"Latest Historical Yr: {last_year}")
    print(f"Last Recorded Yield:  {last_row['Yield']:.2f} kg/ha")
    print(f"Predicted Yield:      {pred_yield:.2f} kg/ha")
    print(f"Last Recorded Prod:   {last_row['Production']:.2f}")
    print(f"Predicted Production: {pred_prod:.2f}")

    # If the user asked for a past year in the dataset, also show the actual value
    actual_row = crop_df[crop_df["Year_Start"] == target_year]
    if not actual_row.empty:
        print(f"Actual Yield ({target_year}): {actual_row.iloc[0]['Yield']:.2f} kg/ha")
        print(f"Actual Prod  ({target_year}): {actual_row.iloc[0]['Production']:.2f}")


if __name__ == "__main__":
    main()
