import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from imblearn.over_sampling import SMOTE
import joblib
import os

# Paths
DATA_PATH = os.path.join("data", "healthcare-dataset-stroke-data.csv")
MODEL_PATH = os.path.join("ml", "stroke_model.pkl")

# Load dataset
df = pd.read_csv(DATA_PATH)

# Drop ID column (not useful for prediction)
df = df.drop(columns=['id'])

# Handle missing values
df['bmi'] = df['bmi'].fillna(df['bmi'].mean())

# Encode categorical columns
categorical_cols = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# --- Create Risk Levels ---
def assign_risk(row):
    # 🚨 High Risk
    if row['stroke'] == 1 or (
        row['age'] > 60 and 
        row['avg_glucose_level'] > 170 and 
        row['hypertension'] == 1
    ):
        return 2
    # 🟡 Low Risk
    elif (row['age'] >= 50 and row['hypertension'] == 1) or row['avg_glucose_level'] > 150:
        return 1
    # 🟢 No Stroke
    else:
        return 0

df['risk_level'] = df.apply(assign_risk, axis=1)

# Features and target
X = df.drop(columns=['stroke', 'risk_level'])
y = df['risk_level']

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# --- Balance dataset with SMOTE ---
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("Before SMOTE:", y_train.value_counts().to_dict())
print("After SMOTE:", y_train_res.value_counts().to_dict())

# Train model
model = RandomForestClassifier(random_state=42, class_weight="balanced")
model.fit(X_train_res, y_train_res)

# Evaluate
y_pred = model.predict(X_test)
print(f"✅ Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model, scaler, and encoders
joblib.dump({
    "model": model,
    "scaler": scaler,
    "label_encoders": label_encoders
}, MODEL_PATH)

print(f"🎉 Model saved to {MODEL_PATH}")
