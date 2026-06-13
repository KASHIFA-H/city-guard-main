import pandas as pd
from sklearn.preprocessing import OneHotEncoder
import joblib
import os


def preprocess_data(df, training=True):
    df = df.copy()

    # -----------------------------------
    # ❌ DROP raw date column completely
    # -----------------------------------
    if "Last_Maintenance_Date" in df.columns:
        df = df.drop(columns=["Last_Maintenance_Date"])

    # -----------------------------------
    # Categorical columns
    # -----------------------------------
    categorical_cols = [
        "Pole_Type",
        "Lamp_Type",
        "Maintenance_Type",
        "Area_Type",
    ]

    encoder_path = "models/streetlight/streetlight_encoder.pkl"

    if training:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoded = encoder.fit_transform(df[categorical_cols])

        os.makedirs("models/streetlight", exist_ok=True)
        joblib.dump(encoder, encoder_path)
    else:
        encoder = joblib.load(encoder_path)
        encoded = encoder.transform(df[categorical_cols])

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(categorical_cols),
        index=df.index,
    )

    df = df.drop(columns=categorical_cols)
    df = pd.concat([df, encoded_df], axis=1)

    return df