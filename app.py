from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# --- LOADING MODEL & SCALER ---
# Get the folder where app.py is running
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Define paths to Model folder (Capital M)
MODEL_PATH = os.path.join(BASE_DIR, 'Model', 'wine_cultivar_model.pkl')
SCALER_PATH = os.path.join(BASE_DIR, 'Model', 'scaler.pkl')

# Load them safely
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print(f"✅ Loaded model and scaler from {BASE_DIR}/Model/")
except FileNotFoundError as e:
    print(f"❌ Error loading files: {e}")
    model = None
    scaler = None

# --- ROUTES ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not scaler:
        return "Error: Model or Scaler not loaded. Check server logs.", 500

    try:
        # Get values from HTML form
        # We expect 6 inputs based on your previous code
        features = [
            float(request.form['alcohol']),
            float(request.form['malic_acid']),
            float(request.form['ash']),
            float(request.form['alcalinity']),
            float(request.form['color_intensity']),
            float(request.form['proline'])
        ]

        # Convert to numpy array and scale
        final_features = np.array([features])
        input_scaled = scaler.transform(final_features)

        # Predict
        prediction = model.predict(input_scaled)[0]
        
        # Format result (Adding 1 as per your original logic: Cultivar 1, 2, 3)
        result_text = f"Cultivar {prediction + 1}"

        return render_template('index.html', prediction_text=f'Predicted Wine Origin: {result_text}')

    except Exception as e:
        return f"Prediction Error: {str(e)}", 400

if __name__ == "__main__":
    app.run(debug=True)