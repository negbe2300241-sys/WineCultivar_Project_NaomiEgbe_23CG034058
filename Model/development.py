# model_development.py

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
import joblib
import pandas as pd

# 1. Load dataset
wine = load_wine()
df = pd.DataFrame(wine.data, columns=wine.feature_names)
df["cultivar"] = wine.target

# 2. Select features (6 only)
features = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "color_intensity",
    "proline"
]

X = df[features]
y = df["cultivar"]

# 3. Feature scaling (MANDATORY)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 5. Train model (multiclass Logistic Regression)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 6. Evaluate model
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# 7. Save model and scaler
joblib.dump(model, "wine_cultivar_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model and scaler saved successfully.")
