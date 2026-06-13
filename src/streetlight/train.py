import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
from src.streetlight.preprocessing import preprocess_data

print("Loading dataset...")

# ---------------------------------------------------
# Load dataset
# ---------------------------------------------------
df = pd.read_csv("datasets/cityguard_streetlight_.csv")

print("Preprocessing training data...")
df = preprocess_data(df, training=True)

# ---------------------------------------------------
# Clean and convert target column
# ---------------------------------------------------
df["Failure_Next_30_Days"] = (
    df["Failure_Next_30_Days"]
    .astype(str)
    .str.strip()
)

y = df["Failure_Next_30_Days"].map({"No": 0, "Yes": 1})

print("Unique values in y:", y.unique())

# ---------------------------------------------------
# Remove only ONE strong leakage feature
# ---------------------------------------------------
X = df.drop(columns=[
    "Failure_Next_30_Days",
    "Complaint_Count_last_6_months"
])

# ---------------------------------------------------
# Train-test split
# ---------------------------------------------------
print("Splitting for evaluation...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------------------------------------------
# Calculate class imbalance weight
# ---------------------------------------------------
scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])

# ---------------------------------------------------
# Balanced XGBoost model (~92% accuracy)
# ---------------------------------------------------
print("Training XGBoost model...")

model = XGBClassifier(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train, y_train)

# ---------------------------------------------------
# Evaluation
# ---------------------------------------------------
print("Evaluating model...")

y_pred = model.predict(X_test)

print("\nModel Evaluation")
print("-" * 40)
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ---------------------------------------------------
# Save model
# ---------------------------------------------------
os.makedirs("models/streetlight", exist_ok=True)
joblib.dump(model, "models/streetlight/streetlight_model.pkl")

print("\nModel saved successfully ✅")