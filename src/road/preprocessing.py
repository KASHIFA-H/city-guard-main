import pandas as pd
import joblib
from sklearn.preprocessing import OneHotEncoder

# Path to save/load encoder
ENCODER_PATH = r"models\road\road_encoder.pkl"


def preprocess_road_data(csv_path, train=True):
    """
    Preprocess road dataset for training or prediction.

    Parameters:
    - csv_path: path to CSV file
    - train: True during training, False during prediction

    Returns:
    - X (processed features)
    - y (target if exists, else None)
    """

    # -----------------------------
    # 1. Load Data
    # -----------------------------
    df = pd.read_csv(csv_path)

    print("Columns in dataset:")
    print(df.columns)

    # -----------------------------
    # 2. Separate Target
    # -----------------------------
    y = None
    if "Road_Failure_Next_6_Months" in df.columns:
        y = df["Road_Failure_Next_6_Months"]
        df = df.drop(columns=["Road_Failure_Next_6_Months"])

    # -----------------------------
    # 3. Drop Non-ML Columns
    # -----------------------------
    drop_cols = [
        "road_id",
        "road_name",
        "area_name",
        "risk_level",
        "Last_Maintenance_Date",
        "last_maintenance_year"
    ]

    df = df.drop(columns=[col for col in drop_cols if col in df.columns])

    # -----------------------------
    # 4. Define Feature Columns
    # -----------------------------
    numeric_cols = [
        "road_age_years",
        "road_length_km",
        "avg_daily_vehicles",
        "total_complaints",
        "recent_complaints_6months",
        "complaint_severity_avg",
        "Months_Since_Last_Inspection"
    ]

    categorical_cols = [
        "zone",
        "road_type",
        "road_material",
        "traffic_load",
        "rainfall_level",
        "water_logging_frequency",
        "maintenance_frequency",
        "maintenance_quality",
        "reported_issues",
        "current_condition"
    ]

    # -----------------------------
    # 5. Split Numeric & Categorical
    # -----------------------------
    df_numeric = df[numeric_cols]
    df_categorical = df[categorical_cols]

    # -----------------------------
    # 6. Encode Categorical Columns
    # -----------------------------
    if train:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoded_array = encoder.fit_transform(df_categorical)

        # Save encoder for prediction use
        joblib.dump(encoder, ENCODER_PATH)
    else:
        encoder = joblib.load(ENCODER_PATH)
        encoded_array = encoder.transform(df_categorical)

    encoded_df = pd.DataFrame(
        encoded_array,
        columns=encoder.get_feature_names_out(categorical_cols)
    )

    # -----------------------------
    # 7. Combine Numeric + Encoded
    # -----------------------------
    X = pd.concat(
        [df_numeric.reset_index(drop=True),
         encoded_df.reset_index(drop=True)],
        axis=1
    )

    print("Preprocessing completed successfully ✅")
    print("Feature shape:", X.shape)

    return X, y