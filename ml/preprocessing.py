import joblib
import numpy as np

MODEL_PATH = "ml/stroke_model.pkl"

# Load saved model and preprocessors
model_data = joblib.load(MODEL_PATH)
model = model_data["model"]
scaler = model_data["scaler"]
label_encoders = model_data["label_encoders"]

def preprocess_input(input_dict):
    # Encode categorical features
    for col, le in label_encoders.items():
        input_dict[col] = le.transform([input_dict[col]])[0]

    # Convert to numpy array in correct order
    features = np.array([
        input_dict["gender"],
        float(input_dict["age"]),
        int(input_dict["hypertension"]),
        int(input_dict["heart_disease"]),
        input_dict["ever_married"],
        input_dict["work_type"],
        input_dict["Residence_type"],
        float(input_dict["avg_glucose_level"]),
        float(input_dict["bmi"]),
        input_dict["smoking_status"]
    ], dtype=float).reshape(1, -1)

    # Scale features
    features_scaled = scaler.transform(features)
    return features_scaled

def predict_stroke(input_dict):
    processed = preprocess_input(input_dict)
    prediction = model.predict(processed)[0]
    return prediction
