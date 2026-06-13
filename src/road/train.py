import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from .preprocessing import preprocess_road_data


# -----------------------------
# 1. Load & Preprocess Dataset
# -----------------------------
data_path =  r"datasets\road\cityguard_roads_train.csv"

X, y = preprocess_road_data(data_path, train=True)

print("\nDataset Loaded Successfully ✅")
print("Total Samples:", len(X))


# -----------------------------
# 2. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain-Test Split Done ✅")
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))


# -----------------------------
# 3. Train Random Forest Model
# -----------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42
)

model.fit(X_train, y_train)

print("\nModel Training Completed ✅")


# -----------------------------
# 4. Evaluate Model
# -----------------------------
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Evaluation")
print("-" * 40)
print(f"Accuracy: {accuracy:.6f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# -----------------------------
# 5. Feature Importance
# -----------------------------
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nTop 10 Important Features:")
print(feature_importance.head(10))


# -----------------------------
# 6. Save Model
# -----------------------------
model_path = r"models/road/road_random_forest.pkl"
joblib.dump(model, model_path)

print(f"\nModel saved successfully in {model_path} ✅")