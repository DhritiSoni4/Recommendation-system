import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

RANDOM_STATE = 42
DATA_PATH = "data/personal_carbon_footprint_behavior.csv"
MODEL_PATH = "model/stacking_model.pkl"
METRICS_PKL_PATH = "model/model_metrics.pkl"
METRICS_JSON_PATH = "model/metrics.json"
FEATURE_IMPORTANCE_PATH = "model/feature_importance.csv"
MODEL_COMPARISON_PATH = "model/model_comparison.json"


def evaluate(model, x_train, x_test, y_train, y_test, preprocessor):
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])
    pipeline.fit(x_train, y_train)
    preds = pipeline.predict(x_test)

    return pipeline, {
        "R2": float(r2_score(y_test, preds)),
        "MAE": float(mean_absolute_error(y_test, preds)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, preds))),
    }


def main():
    df = pd.read_csv(DATA_PATH)

    x = df.drop(columns=["user_id", "carbon_footprint_kg", "carbon_impact_level"])
    y = df["carbon_footprint_kg"]

    cat_cols = ["day_type", "transport_mode", "food_type"]
    num_cols = [
        "distance_km",
        "electricity_kwh",
        "renewable_usage_pct",
        "screen_time_hours",
        "waste_generated_kg",
        "eco_actions",
    ]

    preprocessor = ColumnTransformer([
        ("num", MinMaxScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=RANDOM_STATE
    )

    model_candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "Extra Trees": ExtraTreesRegressor(random_state=RANDOM_STATE),
    }

    comparison = {}
    for name, model in model_candidates.items():
        _, scores = evaluate(model, x_train, x_test, y_train, y_test, preprocessor)
        comparison[name] = scores

    stacking_model = StackingRegressor(
        estimators=[
            ("gb", GradientBoostingRegressor(random_state=RANDOM_STATE)),
            ("et", ExtraTreesRegressor(random_state=RANDOM_STATE)),
        ],
        final_estimator=Ridge(),
    )
    best_pipeline, metrics = evaluate(
        stacking_model, x_train, x_test, y_train, y_test, preprocessor
    )
    comparison["Stacking Regressor"] = metrics

    importance = permutation_importance(
        best_pipeline,
        x_test,
        y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="neg_mean_absolute_error",
    )
    feature_importance = (
        pd.DataFrame(
            {
                "feature": x_test.columns,
                "importance": importance.importances_mean,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    artifact_payload = {
        "model_name": "Stacking Regressor",
        "metrics": metrics,
        "comparison": comparison,
        "dataset": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
        },
    }

    joblib.dump(best_pipeline, MODEL_PATH)
    joblib.dump(preprocessor, "model/preprocessor.pkl")
    joblib.dump(metrics, METRICS_PKL_PATH)
    feature_importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(artifact_payload, f, indent=2)

    with open(MODEL_COMPARISON_PATH, "w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    print("Training complete")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
