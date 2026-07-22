from flask import Flask, render_template, request, make_response
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, label_binarize
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    confusion_matrix, f1_score, recall_score, accuracy_score,
    r2_score, roc_curve, auc
)
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for server
import matplotlib.pyplot as plt
import seaborn as sns
import pdfkit
import os

app = Flask(__name__)

# -------------------------
# Load dataset
# -------------------------
df = pd.read_csv('maternal_risk_500.csv')
df.rename(columns={'Blood': 'Hemoglobin', 'RiskLevel': 'Risk_Level'}, inplace=True)

# Features and target
X = df[['Month', 'Weight', 'BP', 'Sugar', 'Hemoglobin', 'Age']]
y = df['Risk_Level']

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------
# Train model
# -------------------------
class_counts = y.value_counts()
min_class_samples = class_counts.min()
cv_folds = min(min_class_samples, 3)

model = RandomForestClassifier(random_state=42)
scores = cross_val_score(model, X_scaled, y, cv=cv_folds)
model_accuracy = np.mean(scores)
model.fit(X_scaled, y)

print(f"Model cross-validated accuracy: {round(model_accuracy*100,2)}%")

# -------------------------
# Global evaluation metrics
# -------------------------
y_pred = model.predict(X_scaled)
y_numeric = pd.factorize(y)[0]
numeric_pred = pd.factorize(y_pred)[0]

cm = confusion_matrix(y, y_pred)
f1 = f1_score(y, y_pred, average='weighted')
recall = recall_score(y, y_pred, average='weighted')
sensitivity = recall
accuracy = accuracy_score(y, y_pred)
r2 = r2_score(y_numeric, numeric_pred)
mean_val = np.mean(numeric_pred)
std_dev = np.std(numeric_pred)

# Create folder for saving graphs
if not os.path.exists('static'):
    os.makedirs('static')

# -------------------------
# Confusion Matrix Heatmap (visual file)
# -------------------------
plt.figure(figsize=(4, 3))
sns.heatmap(cm, annot=True, fmt='d', cmap='Purples')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig('static/confusion_matrix.png')
plt.close()

# -------------------------
# ROC Curve (One-vs-Rest)
# -------------------------
y_bin = label_binarize(y_numeric, classes=np.arange(len(np.unique(y_numeric))))
y_pred_bin = label_binarize(numeric_pred, classes=np.arange(len(np.unique(numeric_pred))))

plt.figure(figsize=(4, 3))
for i in range(y_bin.shape[1]):
    fpr, tpr, _ = roc_curve(y_bin[:, i], y_pred_bin[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Class {i} (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig('static/roc_curve.png')
plt.close()

# -------------------------
# Histogram of predicted classes
# -------------------------
plt.figure(figsize=(4, 3))
plt.hist(numeric_pred, bins=len(np.unique(numeric_pred)), color='skyblue', edgecolor='black')
plt.title("Histogram of Predicted Risk Levels")
plt.xlabel("Risk Level (encoded)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig('static/histogram.png')
plt.close()

# -------------------------
# FEATURE CORRELATION HEATMAP (NEW)
# -------------------------
# Use the original feature DataFrame (scaled for correlation)
features_df = pd.DataFrame(X_scaled, columns=['Month', 'Weight', 'BP', 'Sugar', 'Hemoglobin', 'Age'])
corr = features_df.corr()

plt.figure(figsize=(5, 4))
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig('static/feature_heatmap.png')
plt.close()

# -------------------------
# Risk Calculation
# -------------------------
def calculate_risk(weight, month, bp, sugar, hb, age):
    causes = []

    if weight < 45:
        causes.append("Weight too low")
    elif weight > 75:
        causes.append("Weight too high")
    if hb < 11:
        causes.append("Hemoglobin too low")
    if bp < 90:
        causes.append("Blood Pressure too low")
    elif bp > 140:
        causes.append("Blood Pressure too high")
    if sugar < 70:
        causes.append("Sugar too low")
    elif sugar > 160:
        causes.append("Sugar too high")
    if age < 18:
        causes.append("Age too low")
    elif age > 35:
        causes.append("Age too high")

    if causes:
        return "High", causes
    else:
        return "Normal", []

# -------------------------
# Precautions
# -------------------------
def give_precautions(risk_level, weight, month):
    risk_level = risk_level.strip().lower()
    if risk_level == 'normal':
        return [
            "✅ Normal condition for this stage.",
            "Continue taking prenatal vitamins as advised by your doctor.",
            "Eat a balanced diet rich in fruits, vegetables, low-fat proteins, and whole grains.",
            "Drink plenty of water and stay hydrated.",
            "Get adequate sleep—aim for 7–9 hours nightly.",
            "Stay active with light exercise; walking and stretching are recommended unless your doctor advises otherwise.",
            "Attend all routine prenatal checkups and screenings.",
            "Avoid harmful substances: do not smoke, drink alcohol, or use illicit drugs."
        ]
    else:
        return [
            "⚠️ High risk detected!",
            "Consult your healthcare provider as soon as possible.",
            "Follow a healthy, balanced diet and take supplements as advised.",
            "Rest adequately and avoid strenuous activities.",
            "Monitor all parameters (weight, BP, sugar, hemoglobin) regularly.",
            "Avoid harmful substances such as smoking, alcohol, or drugs.",
            "Report any unusual symptoms like dizziness, severe fatigue, or swelling immediately."
        ]

# -------------------------
# Flask Routes
# -------------------------
@app.route('/')
def welcome():
    return render_template('1_welcome.html')

@app.route('/login')
def login():
    return render_template('2_login.html')

@app.route('/input')
def input():
    return render_template('3_input.html')

@app.route('/predict', methods=['POST'])
def predict():
    month = int(request.form['month'])
    weight = float(request.form['weight'])
    bp = float(request.form['bp'])
    sugar = float(request.form['sugar'])
    hb = float(request.form['hemoglobin'])
    age = int(request.form['age'])

    risk, causes = calculate_risk(weight, month, bp, sugar, hb, age)
    precaution = give_precautions(risk, weight, month)

    return render_template(
        '4_result.html',
        risk=risk,
        causes=causes,
        precautions=precaution,
        accuracy=round(model_accuracy, 3),
        month=month, weight=weight, bp=bp, sugar=sugar, hemoglobin=hb, age=age,
        f1=round(f1, 3), recall=round(recall, 3), sensitivity=round(sensitivity, 3),
        r2=round(r2, 3), mean_val=round(mean_val, 3), std_dev=round(std_dev, 3),
        confusion_matrix_image='static/confusion_matrix.png',
        roc_curve_image='static/roc_curve.png',
        histogram_image='static/histogram.png',
        feature_heatmap_image='static/feature_heatmap.png'
    )

@app.route('/download_pdf', methods=['POST'])
def download_pdf():
    month = int(request.form.get('month'))
    weight = float(request.form.get('weight'))
    bp = float(request.form.get('bp'))
    sugar = float(request.form.get('sugar'))
    hb = float(request.form.get('hemoglobin'))
    age = int(request.form.get('age'))

    risk, causes = calculate_risk(weight, month, bp, sugar, hb, age)
    precaution = give_precautions(risk, weight, month)

    rendered = render_template(
        '4_result.html',
        risk=risk,
        causes=causes,
        precautions=precaution,
        accuracy=round(model_accuracy, 3),
        month=month, weight=weight, bp=bp, sugar=sugar, hemoglobin=hb, age=age,
        f1=round(f1, 3), recall=round(recall, 3), sensitivity=round(sensitivity, 3),
        r2=round(r2, 3), mean_val=round(mean_val, 3), std_dev=round(std_dev, 3),
        confusion_matrix_image='static/confusion_matrix.png',
        roc_curve_image='static/roc_curve.png',
        histogram_image='static/histogram.png',
        feature_heatmap_image='static/feature_heatmap.png'
    )

    pdf = pdfkit.from_string(rendered, False)
    response = make_response(pdf)
    response.headers['Content-Type'] = 'application/pdf'
    response.headers['Content-Disposition'] = 'attachment; filename=result_card.pdf'
    return response

if __name__ == "__main__":
    app.run(debug=True)


