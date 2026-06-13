import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = BASE_DIR / "datasets" / "cityguard_streetlight_.csv"
OUTPUT_DIR = BASE_DIR / "datasets" / "streetlight"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print("Reading dataset...")
df = pd.read_csv(INPUT_PATH)

print("Applying rule-based failure logic...")

condition = (
    (df['Failure_Count_past_year'] > 6) |
    ((df['Time_Since_Last_Maintenance_days'] > 300) & (df['Complaint_Count_last_6_months'] > 6)) |
    ((df['User_Reported_Severity_1to5'] >= 4) & (df['Complaint_Count_last_6_months'] > 4))
)

df['Failure_Next_30_Days'] = condition.map({True: 'Yes', False: 'No'})

print("Splitting dataset...")
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df['Failure_Next_30_Days']
)

# ✅ Add 15% noise to TRAIN only
print("Adding noise to training data...")
noise_cols = [
    "Failure_Count_past_year",
    "Time_Since_Last_Maintenance_days",
    "Complaint_Count_last_6_months",
    "User_Reported_Severity_1to5"
]

noise_factor = 0.15

for col in noise_cols:
    train_df[col] = train_df[col] * (
        1 + np.random.uniform(-noise_factor, noise_factor, size=len(train_df))
    )

# Avoid negatives
train_df[noise_cols] = train_df[noise_cols].clip(lower=0)

print("Saving files...")
train_df.to_csv(OUTPUT_DIR / "streetlight_train.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "streetlight_test.csv", index=False)

print("Done ✅")
print("Train size:", len(train_df))
print("Test size:", len(test_df))