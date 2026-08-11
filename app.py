import os
import joblib
import gradio as gr

MODEL_PATH = os.path.join(os.path.dirname(__file__), "diabetes.pkl")
model = joblib.load(MODEL_PATH)

# Model was trained on these 4 features, in this order
FEATURE_ORDER = ["Glucose", "BMI", "Age", "BloodPressure"]


def predict_diabetes(glucose, bmi, age, blood_pressure):
    features = [[glucose, bmi, age, blood_pressure]]

    prediction = model.predict(features)[0]

    # Include probabilities if the model supports it
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(features)[0]
        confidence = proba[int(prediction)]
        prob_text = f" (confidence: {confidence:.1%})"
    else:
        prob_text = ""

    if prediction == 1:
        return f"⚠️ Likely Diabetic{prob_text}"
    else:
        return f"✅ Likely Not Diabetic{prob_text}"


demo = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        gr.Number(label="Glucose", info="Plasma glucose concentration"),
        gr.Number(label="BMI", info="Body mass index (weight in kg / height in m^2)"),
        gr.Number(label="Age", info="Age in years"),
        gr.Number(label="Blood Pressure", info="Diastolic blood pressure (mm Hg)"),
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="Diabetes Risk Predictor",
    description=(
        "Enter the values below to predict diabetes risk using a "
        "Random Forest model trained on the Pima Indians Diabetes dataset. "
        "This tool is for educational purposes only and is not a substitute "
        "for professional medical advice."
    ),
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
    )
