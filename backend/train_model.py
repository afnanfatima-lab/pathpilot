import os
import re
import json
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ---------------------------------------
# 1. Load dataset
# ---------------------------------------

DATASET_PATH =r"C:\Users\SANIYA\Downloads\archive\Resume\Resume.csv
df = pd.read_csv(DATASET_PATH)

print("\nDataset loaded successfully!")
print("Original dataset shape:", df.shape)

# ---------------------------------------
# 2. Check and prepare data
# ---------------------------------------

df = df.dropna(subset=["Resume_str", "Category"]).copy()

df["Resume_str"] = df["Resume_str"].astype(str)
df["Category"] = df["Category"].astype(str).str.strip()

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["clean_resume"] = df["Resume_str"].apply(clean_text)

# Remove empty resumes
df = df[df["clean_resume"].str.len() > 0].copy()

# Remove duplicate resume text
before = len(df)
df = df.drop_duplicates(subset=["clean_resume"]).copy()
duplicates_removed = before - len(df)

print("Duplicates removed:", duplicates_removed)
print("Final dataset shape:", df.shape)

print("\nCategory distribution:")
print(df["Category"].value_counts())

# ---------------------------------------
# 3. Separate features and labels
# ---------------------------------------

X = df["clean_resume"]
y = df["Category"]

# ---------------------------------------
# 4. Split training and testing data
# ---------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ---------------------------------------
# 5. Define machine learning models
# ---------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Linear SVM": LinearSVC(
        class_weight="balanced",
        random_state=42
    )
}

results = {}
trained_models = {}

# ---------------------------------------
# 6. Train and evaluate models
# ---------------------------------------

for model_name, classifier in models.items():

    print("\n" + "=" * 55)
    print("Training:", model_name)
    print("=" * 55)

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                max_features=50000,
                min_df=2,
                sublinear_tf=True
            )
        ),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    macro_f1 = f1_score(
        y_test, predictions, average="macro", zero_division=0
    )
    weighted_f1 = f1_score(
        y_test, predictions, average="weighted", zero_division=0
    )

    results[model_name] = {
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": classification_report(
            y_test,
            predictions,
            output_dict=True,
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=sorted(y.unique())
        ).tolist()
    }

    trained_models[model_name] = pipeline

    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print(f"Weighted F1-score: {weighted_f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

# ---------------------------------------
# 7. Select best model using macro F1
# ---------------------------------------

best_model_name = max(
    results,
    key=lambda name: results[name]["macro_f1"]
)

best_model = trained_models[best_model_name]

print("\n" + "=" * 55)
print("BEST MODEL:", best_model_name)
print("=" * 55)

# ---------------------------------------
# 8. Save trained model
# ---------------------------------------

output_folder = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(
    output_folder,
    "pathpilot_resume_classifier.joblib"
)

report_path = os.path.join(
    output_folder,
    "pathpilot_model_evaluation.json"
)

joblib.dump(best_model, model_path)

evaluation = {
    "dataset_records_after_cleaning": int(len(df)),
    "duplicates_removed": int(duplicates_removed),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "category_names": sorted(y.unique().tolist()),
    "selected_model": best_model_name,
    "results": results
}

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(evaluation, file, indent=4)

print("\nTraining completed successfully!")
print("Saved model:", model_path)
print("Saved evaluation report:", report_path)