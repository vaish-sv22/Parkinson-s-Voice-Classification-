from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model
model = joblib.load("parkinsons_model.pkl")

@app.route("/")
def home():
    return render_template("index2.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = [
            float(request.form["MDVP_Fo"]),
            float(request.form["MDVP_Fhi"]),
            float(request.form["MDVP_Flo"]),
            float(request.form["MDVP_Jitter"]),
            float(request.form["MDVP_Jitter_Abs"]),
            float(request.form["MDVP_RAP"]),
            float(request.form["MDVP_PPQ"]),
            float(request.form["Jitter_DDP"]),
            float(request.form["MDVP_Shimmer"]),
            float(request.form["MDVP_Shimmer_dB"]),
            float(request.form["Shimmer_APQ3"]),
            float(request.form["Shimmer_APQ5"]),
            float(request.form["MDVP_APQ"]),
            float(request.form["Shimmer_DDA"]),
            float(request.form["NHR"]),
            float(request.form["HNR"]),
            float(request.form["RPDE"]),
            float(request.form["DFA"]),
            float(request.form["spread1"]),
            float(request.form["spread2"]),
            float(request.form["D2"]),
            float(request.form["PPE"])
        ]

        prediction = model.predict([features])[0]

        if prediction == 1:
            result = "🩺 Parkinson's Disease Detected"
            message = "Please consult a neurologist for further medical evaluation."
        else:
            result = "✅ Healthy"
            message = "No Parkinson's disease detected based on the given voice features."

        return render_template(
            "result2.html",
            prediction=result,
            message=message
        )

    except Exception as e:
        return f"Error: {e}"


if __name__ == "__main__":
    app.run(debug=True)
