
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sentence_transformers import SentenceTransformer

from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    f1_score
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

DATASET_PATH = Path("datasets/pathpilot_skill_training_data.csv")

# IMPORTANT:
# Save the newly trained model separately.
# Do not overwrite the model currently used by main.py.
MODEL_OUTPUT_PATH = Path(
    "models/pathpilot_skill_match_model_candidate.joblib"
)

SENTENCE_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

RANDOM_STATE = 42

TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20


# ==========================================
# 2. LOAD AND VALIDATE DATASET
# ==========================================

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

required_columns = [
    "profile_id",
    "required_skill",
    "candidate_skills",
    "job_description",
    "target"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing dataset columns: {missing_columns}"
    )

df = df[required_columns].copy()

for col in required_columns[:-1]:
    df[col] = df[col].fillna("").astype(str).str.strip()

if df[required_columns[:-1]].eq("").any().any():
    raise ValueError(
        "Dataset contains empty profile IDs, required skills, "
        "candidate skills, or job descriptions. "
        "Clean these records before training."
    )

df["target"] = pd.to_numeric(
    df["target"],
    errors="raise"
).astype(int)

if not set(df["target"].unique()).issubset({0, 1}):
    raise ValueError(
        "Target must contain only 0 = Missing and 1 = Matched."
    )

if df["target"].nunique() != 2:
    raise ValueError(
        "Training requires both Missing and Matched examples."
    )

if df["profile_id"].nunique() < 10:
    raise ValueError(
        "Not enough unique candidate profiles for reliable "
        "group-based training and evaluation."
    )

print("\n========== DATASET REPORT ==========")

print("Total records:", len(df))
print("Unique candidate profiles:", df["profile_id"].nunique())

print("\nLabel distribution:")
print(
    df["target"].value_counts().rename(
        index={0: "Missing", 1: "Matched"}
    )
)

print("\nLabel percentages:")
print(
    (df["target"].value_counts(normalize=True) * 100).round(2)
)


# ==========================================
# 3. LOAD SENTENCE TRANSFORMER
# ==========================================

print("\nLoading semantic encoder...")

encoder = SentenceTransformer(SENTENCE_MODEL_NAME)

print("Semantic encoder loaded successfully.")


# ==========================================
# 4. PREPARE TEXT PAIRS
# ==========================================

# IMPORTANT:
# These text formats must remain identical to
# build_semantic_features() in main.py.

required_texts = (
    "Required skill: "
    + df["required_skill"]
    + ". Job context: "
    + df["job_description"]
).tolist()

candidate_texts = (
    "Candidate's demonstrated skills: "
    + df["candidate_skills"]
).tolist()


# ==========================================
# 5. GENERATE SEMANTIC EMBEDDINGS
# ==========================================

print("\nGenerating semantic embeddings...")

all_texts = list(
    dict.fromkeys(required_texts + candidate_texts)
)

print("Unique texts to encode:", len(all_texts))

unique_embeddings = encoder.encode(
    all_texts,
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

embedding_map = {
    text: embedding
    for text, embedding in zip(all_texts, unique_embeddings)
}

required_embeddings = np.asarray(
    [embedding_map[text] for text in required_texts],
    dtype=np.float32
)

candidate_embeddings = np.asarray(
    [embedding_map[text] for text in candidate_texts],
    dtype=np.float32
)

print("Required embedding shape:", required_embeddings.shape)
print("Candidate embedding shape:", candidate_embeddings.shape)


# ==========================================
# 6. CREATE SEMANTIC FEATURES
# ==========================================

cosine_similarity = np.sum(
    required_embeddings * candidate_embeddings,
    axis=1,
    keepdims=True
)

difference = np.abs(
    required_embeddings - candidate_embeddings
)

product = (
    required_embeddings * candidate_embeddings
)

X = np.concatenate(
    [
        required_embeddings,
        candidate_embeddings,
        difference,
        product,
        cosine_similarity
    ],
    axis=1
)

y = df["target"].to_numpy()
groups = df["profile_id"].to_numpy()

print("\nFeature matrix shape:", X.shape)


# ==========================================
# 7. GROUP-BASED TRAIN / VALIDATION / TEST
# ==========================================

# First separate the final test set.
# Candidate profiles cannot appear in both sets.

test_splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE
)

train_val_indices, test_indices = next(
    test_splitter.split(X, y, groups)
)

# Now separate training and validation data.
# This split is performed only on the remaining profiles.

train_val_groups = groups[train_val_indices]

validation_splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=VALIDATION_SIZE,
    random_state=RANDOM_STATE
)

relative_train_indices, relative_val_indices = next(
    validation_splitter.split(
        X[train_val_indices],
        y[train_val_indices],
        train_val_groups
    )
)

train_indices = train_val_indices[relative_train_indices]
val_indices = train_val_indices[relative_val_indices]

X_train = X[train_indices]
X_val = X[val_indices]
X_test = X[test_indices]

y_train = y[train_indices]
y_val = y[val_indices]
y_test = y[test_indices]

train_profiles = set(groups[train_indices])
val_profiles = set(groups[val_indices])
test_profiles = set(groups[test_indices])

assert train_profiles.isdisjoint(val_profiles)
assert train_profiles.isdisjoint(test_profiles)
assert val_profiles.isdisjoint(test_profiles)

for name, labels in [
    ("Training", y_train),
    ("Validation", y_val),
    ("Testing", y_test)
]:
    if len(np.unique(labels)) != 2:
        raise ValueError(
            f"{name} split does not contain both classes. "
            "The model cannot be evaluated reliably with this split."
        )

print("\n========== DATA SPLIT REPORT ==========")

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

print("Training profiles:", len(train_profiles))
print("Validation profiles:", len(val_profiles))
print("Testing profiles:", len(test_profiles))


# ==========================================
# 8. TRAIN CLASSIFIER
# ==========================================

print("\nTraining semantic skill classifier...")

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=RANDOM_STATE
)

model.fit(X_train, y_train)

print("Model training completed.")


# ==========================================
# 9. SELECT THRESHOLD USING VALIDATION DATA
# ==========================================

# Do not use the test set to choose the threshold.

validation_probabilities = model.predict_proba(X_val)[:, 1]

threshold_candidates = np.unique(
    np.concatenate(
        [
            np.linspace(0.10, 0.90, 161),
            validation_probabilities
        ]
    )
)

best_threshold = 0.50
best_balanced_accuracy = -1

for threshold in threshold_candidates:

    validation_predictions = (
        validation_probabilities >= threshold
    ).astype(int)

    score = balanced_accuracy_score(
        y_val,
        validation_predictions
    )

    # Prefer the threshold closest to 0.50 when
    # multiple thresholds have the same score.

    if (
        score > best_balanced_accuracy
        or (
            np.isclose(score, best_balanced_accuracy)
            and abs(threshold - 0.50)
            < abs(best_threshold - 0.50)
        )
    ):
        best_balanced_accuracy = score
        best_threshold = float(threshold)

print("\n========== THRESHOLD SELECTION ==========")

print("Selected threshold:", round(best_threshold, 4))

print(
    "Validation balanced accuracy:",
    round(best_balanced_accuracy, 4)
)


# ==========================================
# 10. FINAL EVALUATION ON UNSEEN TEST DATA
# ==========================================

# Test data is used only after threshold selection.

test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

default_predictions = (
    test_probabilities >= 0.50
).astype(int)

print("\n========== TEST PROBABILITY DISTRIBUTION ==========")

print("Minimum:", round(test_probabilities.min(), 4))
print("Maximum:", round(test_probabilities.max(), 4))
print("Mean:", round(test_probabilities.mean(), 4))

print("\n========== DEFAULT THRESHOLD: 0.50 ==========")

print(
    "Accuracy:",
    round(accuracy_score(y_test, default_predictions), 4)
)

print(
    "Balanced accuracy:",
    round(balanced_accuracy_score(y_test, default_predictions), 4)
)

print("\n========== SELECTED THRESHOLD ==========")

print("Threshold:", round(best_threshold, 4))

print(
    "Accuracy:",
    round(accuracy_score(y_test, test_predictions), 4)
)

print(
    "Balanced accuracy:",
    round(balanced_accuracy_score(y_test, test_predictions), 4)
)

print(
    "Macro F1:",
    round(
        f1_score(
            y_test,
            test_predictions,
            average="macro"
        ),
        4
    )
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=["Missing", "Matched"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1]
    )
)

if len(np.unique(y_test)) == 2:
    print(
        "\nROC-AUC:",
        round(
            roc_auc_score(y_test, test_probabilities),
            4
        )
    )


# ==========================================
# 11. SAVE NEW MODEL SEPARATELY
# ==========================================

MODEL_OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

model_bundle = {
    "model": model,
    "sentence_model_name": SENTENCE_MODEL_NAME,
    "feature_version": 1,
    "threshold": best_threshold,
    "validation_balanced_accuracy": float(
        best_balanced_accuracy
    ),
    "test_accuracy": float(
        accuracy_score(y_test, test_predictions)
    ),
    "test_balanced_accuracy": float(
        balanced_accuracy_score(y_test, test_predictions)
    ),
    "test_roc_auc": float(
        roc_auc_score(y_test, test_probabilities)
    )
}

joblib.dump(
    model_bundle,
    MODEL_OUTPUT_PATH
)

print("\n========== TRAINING COMPLETE ==========")

print("New model saved successfully.")
print("Location:", MODEL_OUTPUT_PATH)
print("Selected threshold:", round(best_threshold, 4))

print(
    "\nYour existing model has NOT been overwritten."
)
