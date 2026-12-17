import csv
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd


root = Path(__file__).resolve().parent
rng = np.random.default_rng(2026)
n = 300

# Synthetic records are generated without names or identifiers.
attendance = np.clip(rng.normal(78, 12, n), 35, 100)
quiz = np.clip(rng.normal(72, 15, n), 20, 100)
assignment = np.clip(rng.normal(74, 13, n), 20, 100)
study_hours = np.clip(rng.normal(7.5, 3.2, n), 1, 20)
previous_gpa = np.clip(rng.normal(2.75, 0.55, n), 1.0, 4.0)

risk_score = (
    0.050 * attendance
    + 0.040 * quiz
    + 0.042 * assignment
    + 0.45 * study_hours
    + 18 * previous_gpa
    + rng.normal(0, 10, n)
)
threshold = np.median(risk_score)
pass_fail = (risk_score >= threshold).astype(int)

df = pd.DataFrame(
    {
        "attendance_pct": attendance,
        "quiz_avg": quiz,
        "assignment_avg": assignment,
        "study_hours": study_hours,
        "previous_gpa": previous_gpa,
        "pass_fail": pass_fail,
    }
)

# Introduce realistic missing values into 3% of feature cells.
for col in ["attendance_pct", "quiz_avg", "assignment_avg", "study_hours", "previous_gpa"]:
    mask = rng.random(n) < 0.03
    df.loc[mask, col] = np.nan

df.to_csv(root / "student_academic_risk.csv", index=False, float_format="%.2f")

notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def markdown(source):
    notebook["cells"].append(
        {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}
    )


def code(source):
    notebook["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": source.splitlines(True),
        }
    )


markdown("""# Early-Warning System for Student Academic Risk

This notebook implements and compares two classifiers for predicting whether a synthetic student record will pass or fail.
The dataset contains no names, IDs, or other personally identifying information.
""")

markdown("""## 1. Dataset source and reproducibility

The `student_academic_risk.csv` file is synthetic. It was generated deterministically (seed `2026`) using a realistic generative process:
attendance, quiz, assignment, study-hour, and previous-GPA distributions were sampled, combined into a risk score, and then
thresholded at the score median to create pass/fail labels. Randomly selected feature values were set to missing. This is a
teaching dataset, not evidence from real students.
""")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)

RANDOM_STATE = 42
""")

markdown("""## 2. Data preparation

The target is `pass_fail`: 1 means pass and 0 means fail. The five features are selected because they represent academic
performance and engagement. Attendance, quiz and assignment measures indicate current academic engagement and performance;
study hours indicate learning effort; previous GPA provides historical academic context. The target is kept out of the feature
matrix.
""")

code("""# Load and inspect the dataset.
data = pd.read_csv("student_academic_risk.csv")
display(data.head())
print("Shape:", data.shape)
print("\\nData types:")
print(data.dtypes)
print("\\nMissing values:")
print(data.isna().sum())
print("\\nTarget distribution:")
print(data["pass_fail"].value_counts().sort_index())
""")

code("""features = [
    "attendance_pct",
    "quiz_avg",
    "assignment_avg",
    "study_hours",
    "previous_gpa",
]
X = data[features]
y = data["pass_fail"]

# Median imputation is appropriate for numeric features with skew/outliers.
numeric_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
])

tree_preprocessor = numeric_preprocessor
logistic_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
)
print("Training rows:", len(X_train), "Test rows:", len(X_test))
""")

markdown("""## 3. Model implementation

Preprocessing is placed inside pipelines so it is fitted only on training data. Logistic regression is scaled because
regularized linear optimization is sensitive to feature units. The decision tree does not require scaling.
""")

code("""tree_model = Pipeline([
    ("preprocessing", tree_preprocessor),
    ("classifier", DecisionTreeClassifier(
        max_depth=5, random_state=RANDOM_STATE
    )),
])

logistic_model = Pipeline([
    ("preprocessing", logistic_preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000, random_state=RANDOM_STATE
    )),
])

tree_model.fit(X_train, y_train)
logistic_model.fit(X_train, y_train)

predictions = {
    "Decision Tree": tree_model.predict(X_test),
    "Logistic Regression": logistic_model.predict(X_test),
}
""")

markdown("""## 4. Evaluation

The metrics below are calculated on the held-out test set. Recall is especially important for an early-warning context because
a false negative could mean failing to alert a student who needs support. Precision also matters to avoid excessive false alarms.
""")

code("""rows = []
for name, prediction in predictions.items():
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, prediction),
        "Precision": precision_score(y_test, prediction, zero_division=0),
        "Recall": recall_score(y_test, prediction, zero_division=0),
        "F1-score": f1_score(y_test, prediction, zero_division=0),
    })

metrics = pd.DataFrame(rows).set_index("Model")
display(metrics.style.format("{:.3f}"))

# Select using F1, with recall as a tie-breaker for early-warning sensitivity.
f1_scores = metrics["F1-score"]
f1_best = f1_scores[f1_scores == f1_scores.max()]
if len(f1_best) > 1:
    selected_name = f1_best.index[f1_best.index.map(lambda n: metrics.loc[n, "Recall"]).argmax()]
else:
    selected_name = f1_best.index[0]

print("Selected model:", selected_name)
selected_prediction = predictions[selected_name]
cm = confusion_matrix(y_test, selected_prediction)
ConfusionMatrixDisplay(cm, display_labels=["Fail", "Pass"]).plot(cmap="Blues")
plt.title(f"Confusion Matrix - {selected_name}")
plt.show()
print("\\nClassification report:")
print(classification_report(y_test, selected_prediction, target_names=["Fail", "Pass"]))
""")

markdown("""## 5. AI-based recommendation

**Useful pattern or limitation:** The synthetic dataset has a deliberately broad, noisy relationship; the models can identify
patterns associated with pass/fail but should not be assumed to capture causation. Missing or unobserved factors (course
difficulty, health, workload, accessibility needs) may limit reliability.

**Recommendation 1:** Offer proactive academic check-ins and tutoring to students flagged for support, especially when
multiple academic and engagement indicators are weak.

**Recommendation 2:** Use model flags as a trigger for a human-reviewed, non-punitive support process and monitor false
positives/false negatives over time.

An early-warning prediction is a probabilistic signal for additional support and review, not a final judgement. A student may
change their circumstances, model errors can occur, and acting only on the label could stigmatize or disadvantage a student.
""")

markdown("""## 6. Results summary

Run the code cells above and read the metrics table and confusion matrix. Report the held-out results here in the submitted
notebook after execution. The model-selection logic prioritizes F1 (and recall on a F1 tie), rather than accuracy alone,
because both false negatives and false positives affect the early-support process.
""")

code("""# Print concise, final evidence from this execution.
display(metrics)
print(f"Selected model: {selected_name}")
print("Confusion matrix (rows=true [Fail, Pass], columns=predicted [Fail, Pass]):")
print(cm)
""")

with (root / "student_risk_assignment.ipynb").open("w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)

(root / "requirements.txt").write_text(
    "pandas\nnumpy\nmatplotlib\nscikit-learn\njupyter\n",
    encoding="utf-8",
)

readme = """# Early-Warning System for Student Academic Risk

## Files
- `student_risk_assignment.ipynb` - complete assignment notebook
- `student_academic_risk.csv` - 300-row synthetic dataset
- `requirements.txt` - Python packages

## Run
```bash
python -m pip install -r requirements.txt
jupyter notebook student_risk_assignment.ipynb
```
Run all notebook cells before submission.

## Git setup
```bash
cd "<repository-folder>"
git init
git branch -M main
git config user.name "Your Name"
git config user.email "your.email@example.com"
git add .
git commit -m "Initial project setup"
# Make subsequent meaningful edits, then:
git add student_academic_risk.csv
git commit -m "Add and document synthetic dataset"
git add student_risk_assignment.ipynb
git commit -m "Implement data preparation and ML models"
git add student_risk_assignment.ipynb
git commit -m "Add evaluation, recommendations and results"
git log --oneline
```

Create an empty remote repository (for example on GitHub), then:
```bash
git remote add origin <your-repository-url>
git push -u origin main
```
Do not commit virtual-environment folders or generated caches.
"""
(root / "README.md").write_text(readme, encoding="utf-8")
print("Created assignment files.")
