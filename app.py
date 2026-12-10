from flask import Flask, render_template, request
from ml.preprocessing import predict_stroke

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    prediction_text = None
    if request.method == "POST":
        form_data = {
            "gender": request.form["gender"],
            "age": float(request.form["age"]),
            "hypertension": int(request.form["hypertension"]),
            "heart_disease": int(request.form["heart_disease"]),
            "ever_married": request.form["ever_married"],
            "work_type": request.form["work_type"],
            "Residence_type": request.form["Residence_type"],
            "avg_glucose_level": float(request.form["avg_glucose_level"]),
            "bmi": float(request.form["bmi"]),
            "smoking_status": request.form["smoking_status"],
        }
        
        prediction = predict_stroke(form_data)

        # Now we check for 3 cases
        if prediction == 2:
            prediction_text = "🚨 High Risk of Stroke"
        elif prediction == 1:
            prediction_text = "🟡 Low Risk of Stroke"
        else:
            prediction_text = "🟢 No Stroke Detected"

    return render_template("index.html", prediction=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)
