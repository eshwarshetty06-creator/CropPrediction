"""
Step 3: Feature Engineering, Random Forest Training & Evaluation
Trains one RandomForestRegressor per crop to predict year-over-year change,
evaluates on 2014-2025 against a previous-year baseline, and saves crop_models.pkl.
"""

from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


FEATURES = ["Diff_Last_Year", "Gap_From_3Yr_Avg"]
TEST_START_YEAR = 2014


def create_features(crop_df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Create lag features and year-over-year change target for a single crop."""
    g = crop_df.sort_values("Year_Start").copy()

    # Historical values from previous years
    g["Lag1"] = g[target].shift(1)
    g["Lag2"] = g[target].shift(2)
    g["Roll3"] = g[target].shift(1).rolling(3).mean()

    # Input features:
    # 1. Recent momentum (how much it changed last year)
    g["Diff_Last_Year"] = g["Lag1"] - g["Lag2"]
    # 2. Mean reversion (whether last year was above or below its 3-year average)
    g["Gap_From_3Yr_Avg"] = g["Lag1"] - g["Roll3"]

    # Target: change from last year to this year
    g["Target_Change"] = g[target] - g["Lag1"]

    return g.dropna().copy()


def build_rf_model() -> RandomForestRegressor:
    """Create a shallow Random Forest to avoid overfitting on small per-crop data."""
    return RandomForestRegressor(
        n_estimators=100,
        max_depth=3,
        min_samples_leaf=5,
        random_state=42,
    )


def train_and_evaluate(df: pd.DataFrame, target: str) -> tuple[dict, pd.DataFrame]:
    """Train per-crop Random Forest models, evaluate on 2014-2025, then refit on all data."""
    all_results = []
    final_models = {}
    crops_beating_baseline = 0

    for crop, crop_df in df.groupby("Crop"):
        featured = create_features(crop_df, target)

        train = featured[featured["Year_Start"] < TEST_START_YEAR]
        test = featured[featured["Year_Start"] >= TEST_START_YEAR].copy()

        # 1. Evaluate chronologically (train on < 2014, test on 2014-2025)
        eval_model = build_rf_model()
        eval_model.fit(train[FEATURES], train["Target_Change"])

        predicted_change = eval_model.predict(test[FEATURES])
        test["Predicted"] = test["Lag1"] + predicted_change
        test["Baseline"] = test["Lag1"]
        test["Crop"] = crop

        crop_model_mae = mean_absolute_error(test[target], test["Predicted"])
        crop_base_mae = mean_absolute_error(test[target], test["Baseline"])
        if crop_model_mae < crop_base_mae:
            crops_beating_baseline += 1

        all_results.append(test[["Crop", "Year_Start", target, "Predicted", "Baseline"]])

        # 2. Refit on ALL available years (up to 2025) for future predictions
        full_model = build_rf_model()
        full_model.fit(featured[FEATURES], featured["Target_Change"])
        final_models[crop] = full_model

    eval_df = pd.concat(all_results, ignore_index=True)

    # Overall metrics across all 26 crops on 2014-2025
    model_mae = mean_absolute_error(eval_df[target], eval_df["Predicted"])
    model_rmse = root_mean_squared_error(eval_df[target], eval_df["Predicted"])
    model_r2 = r2_score(eval_df[target], eval_df["Predicted"])

    base_mae = mean_absolute_error(eval_df[target], eval_df["Baseline"])
    base_rmse = root_mean_squared_error(eval_df[target], eval_df["Baseline"])
    base_r2 = r2_score(eval_df[target], eval_df["Baseline"])

    print(f"\n=== {target.upper()} RANDOM FOREST EVALUATION (Test: {TEST_START_YEAR}-2025) ===")
    print(f"Test rows: {len(eval_df)} across {eval_df['Crop'].nunique()} crops")
    print(f"Random Forest -> MAE: {model_mae:.3f} | RMSE: {model_rmse:.3f} | R2: {model_r2:.4f}")
    print(f"Baseline      -> MAE: {base_mae:.3f} | RMSE: {base_rmse:.3f} | R2: {base_r2:.4f}")
    print(f"Crops beating baseline: {crops_beating_baseline} / 26")

    return final_models, eval_df


def save_evaluation_plot(yield_eval: pd.DataFrame) -> None:
    """Plot Actual vs Predicted Yield (2014-2025) for 4 major crops."""
    Path("eda_plots").mkdir(exist_ok=True)
    sample_crops = ["Rice", "Wheat", "Maize", "Sugarcane"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)

    for ax, crop in zip(axes.flat, sample_crops):
        sub = yield_eval[yield_eval["Crop"] == crop]
        ax.plot(sub["Year_Start"], sub["Yield"], "o-", label="Actual", linewidth=2)
        ax.plot(sub["Year_Start"], sub["Predicted"], "s--", label="Predicted (RF)", linewidth=2)
        ax.set_title(f"{crop} Yield (Test Set 2014-2025)")
        ax.set_ylabel("Yield (kg/ha)")
        ax.legend()
        ax.grid(True, alpha=0.3)

    axes[1, 0].set_xlabel("Year")
    axes[1, 1].set_xlabel("Year")
    fig.suptitle("Random Forest Evaluation: Actual vs Predicted Yield (2014-2025)", fontsize=13)
    fig.tight_layout()
    fig.savefig("eda_plots/4_model_evaluation.png", dpi=150)
    plt.close(fig)
    print("\nSaved evaluation chart to eda_plots/4_model_evaluation.png")


def main() -> None:
    df = pd.read_csv("clean_crop_data.csv")

    yield_models, yield_eval = train_and_evaluate(df, "Yield")
    production_models, _ = train_and_evaluate(df, "Production")

    joblib.dump({
        "yield_models": yield_models,
        "production_models": production_models,
    }, "crop_models.pkl")
    print("\nSaved trained Random Forest models to crop_models.pkl")

    save_evaluation_plot(yield_eval)


if __name__ == "__main__":
    main()
