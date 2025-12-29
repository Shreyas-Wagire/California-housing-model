import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"
INPUT_FILE = "input.csv"
OUTPUT_FILE = "Output.csv"

def build_pipeline(num_attribs, cat_attribs):

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])

    return full_pipeline


if not os.path.exists(MODEL_FILE):

    print("Training model...")

    housing = pd.read_csv("housing.csv")

    # Create income categories for stratified split
    housing["income_cat"] = pd.cut(
        housing["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5]
    )

    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    for train_idx, test_idx in split.split(housing, housing["income_cat"]):
        train_set = housing.loc[train_idx].drop("income_cat", axis=1)
        test_set = housing.loc[test_idx].drop("income_cat", axis=1)

    # Save unseen test data for inference
    test_set.drop("median_house_value", axis=1).to_csv(INPUT_FILE, index=False)

    housing_labels = train_set["median_house_value"].copy()
    housing_features = train_set.drop("median_house_value", axis=1)

    num_attribs = housing_features.drop("ocean_proximity", axis=1).columns.tolist()
    cat_attribs = ["ocean_proximity"]

    pipeline = build_pipeline(num_attribs, cat_attribs)

    housing_prepared = pipeline.fit_transform(housing_features)

    model = RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, housing_labels)

    # Evaluate model
    predictions = model.predict(housing_prepared)
    rmse = root_mean_squared_error(housing_labels, predictions)
    print("Training RMSE:", rmse)

    # Save everything
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)

    print("Model and pipeline saved.")
    print("Run the script again to perform inference.")

else:

    print("Running inference...")

    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv(INPUT_FILE)

    transformed_input = pipeline.transform(input_data)

    predictions = model.predict(transformed_input)

    input_data["median_house_value"] = predictions

    input_data.to_csv(OUTPUT_FILE, index=False)

    print("Inference completed.")
    print("Predictions saved to", OUTPUT_FILE)
