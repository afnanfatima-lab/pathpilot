
import pandas as pd
import numpy as np
import json
import re
import joblib

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

DATA = Path("datasets/pathpilot_training_data.csv")
PROFILE_FILE = Path("datasets/synthetic_profiles.json")
OUTPUT = Path("models")

OUTPUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA)

with open(PROFILE_FILE, "r", encoding="utf-8") as f:
    profiles = json.load(f)

profile_map = {
    str(p["profile_id"]): p
    for p in profiles
}

print("Training records loaded:", len(df))
print("Candidate profiles loaded:", len(profiles))


# --------------------------------------------------
# 2. PREPARE TEXT FEATURES
# --------------------------------------------------

text_columns = [
    "candidate_skills",
    "candidate_roles",
    "candidate_domains",
    "candidate_career_intent",
    "job_title",
    "job_description",
    "job_industry",
    "job_function",
    "job_role_family",
    "job_domain"
]

for col in text_columns:
    df[col] = df[col].fillna("").astype(str)

df["general_text"] = df[text_columns].agg(" ".join, axis=1)

df["location_text"] = (
    df["preferred_locations"].fillna("").astype(str)
    + " "
    + df["job_location"].fillna("").astype(str)
)

# Avoid incompatible fillna operations.
for col in ["candidate_seniority", "job_seniority"]:
    df[col] = df[col].fillna("Unknown").astype(str)


# --------------------------------------------------
# 3. BUILD SKILL VOCABULARY FROM PROFILES
# --------------------------------------------------

skill_frequency = {}

for profile in profiles:
    skills = (
        profile.get("skills_primary", [])
        + profile.get("skills_secondary", [])
    )

    for skill in skills:
        skill = str(skill).strip()

        if skill:
            skill_frequency[skill] = (
                skill_frequency.get(skill, 0) + 1
            )

# Ignore rare and ambiguous short terms.
skill_vocabulary = [
    skill
    for skill, frequency in skill_frequency.items()
    if frequency >= 2
    and len(re.sub(r"[^a-z0-9+#.]", "", skill.lower())) >= 3
]

# Match longer phrases first.
skill_vocabulary.sort(key=len, reverse=True)

print("\nSkill vocabulary size:", len(skill_vocabulary))

# Save vocabulary for runtime predictions
vocabulary_path = OUTPUT / "pathpilot_skill_vocabulary.json"

with open(vocabulary_path, "w", encoding="utf-8") as f:
    json.dump(skill_vocabulary, f, indent=4)

print("Skill vocabulary saved:", vocabulary_path)


# --------------------------------------------------
# 4. EXTRACT REQUIRED SKILLS FROM JOB DESCRIPTIONS
# --------------------------------------------------

def normalize_skill(skill):
    return re.sub(
        r"[^a-z0-9+#.]",
        "",
        str(skill).lower()
    )


# Build one combined regex instead of checking
# every skill separately in every description.

patterns = []

for skill in skill_vocabulary:
    pattern = re.escape(skill.strip())
    pattern = re.sub(r"\\\s+", r"\\s+", pattern)
    patterns.append(pattern)

if patterns:
    skill_pattern = re.compile(
        r"(?<![a-zA-Z0-9])(?:"
        + "|".join(patterns)
        + r")(?![a-zA-Z0-9])",
        re.IGNORECASE
    )
else:
    skill_pattern = None


def extract_required_skills(description):

    if skill_pattern is None:
        return set()

    matches = skill_pattern.findall(str(description))

    return {
        normalize_skill(skill)
        for skill in matches
    }


# --------------------------------------------------
# 5. CREATE EXPLICIT SKILL MATCHING FEATURES
# --------------------------------------------------

skill_features = []

for _, row in df.iterrows():

    profile_id = row["pair_id"].split("_", 1)[0]
    profile = profile_map.get(profile_id, {})

    raw_candidate_skills = (
        profile.get("skills_primary", [])
        + profile.get("skills_secondary", [])
    )

    candidate_skills = {
        normalize_skill(skill)
        for skill in raw_candidate_skills
    }

    required_skills = extract_required_skills(
        row["job_description"]
    )

    matched_skills = candidate_skills & required_skills

    candidate_count = len(candidate_skills)
    required_count = len(required_skills)
    matched_count = len(matched_skills)

    coverage = (
        matched_count / required_count
        if required_count else 0
    )

    precision = (
        matched_count / candidate_count
        if candidate_count else 0
    )

    skill_features.append({
        "matched_skill_count": matched_count,
        "required_skill_count": required_count,
        "candidate_skill_count": candidate_count,
        "skill_coverage": coverage,
        "skill_precision": precision
    })


skill_df = pd.DataFrame(skill_features, index=df.index)

df = pd.concat([df, skill_df], axis=1)

print("\nSkill feature extraction completed.")
print("Average matched skills:",
      round(df["matched_skill_count"].mean(), 2))
print("Average required skills:",
      round(df["required_skill_count"].mean(), 2))
print("Average skill coverage:",
      round(df["skill_coverage"].mean(), 3))


# --------------------------------------------------
# 6. SPLIT DATA BY CANDIDATE PROFILE
# --------------------------------------------------

groups = df["pair_id"].str.split(
    "_", n=1
).str[0]

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(df, groups=groups)
)

train = df.iloc[train_idx]
test = df.iloc[test_idx]

print("\nTraining records:", len(train))
print("Testing records:", len(test))
print("Training profiles:", groups.iloc[train_idx].nunique())
print("Testing profiles:", groups.iloc[test_idx].nunique())


# --------------------------------------------------
# 7. MODEL CREATION
# --------------------------------------------------

def build_model(
    text_column,
    categorical_columns,
    numeric_columns
):

    transformers = [
        (
            "text",
            TfidfVectorizer(
                max_features=15000,
                ngram_range=(1, 2),
                min_df=2,
                sublinear_tf=True
            ),
            text_column[0]
        )
    ]

    if categorical_columns:

        transformers.append((
            "categories",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        ))

    if numeric_columns:

        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler(with_mean=False)
            )
        ])

        transformers.append((
            "numeric",
            numeric_pipeline,
            numeric_columns
        ))

    preprocessing = ColumnTransformer(transformers)

    return Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", Ridge(alpha=10.0))
    ])


# --------------------------------------------------
# 8. CONFIGURE FOUR MODELS
# --------------------------------------------------

model_configs = {

    "skills": {
        "target": "skills_score",
        "text": ["general_text"],
        "categorical": [],
        "numeric": [
            "matched_skill_count",
            "required_skill_count",
            "candidate_skill_count",
            "skill_coverage",
            "skill_precision"
        ]
    },

    "seniority": {
        "target": "seniority_score",
        "text": ["general_text"],
        "categorical": [
            "candidate_seniority",
            "job_seniority"
        ],
        "numeric": ["candidate_experience"]
    },

    "domain": {
        "target": "domain_score",
        "text": ["general_text"],
        "categorical": [],
        "numeric": []
    },

    "location": {
        "target": "location_score",
        "text": ["location_text"],
        "categorical": [
            "remote_preference",
            "job_remote"
        ],
        "numeric": []
    }
}


# --------------------------------------------------
# 9. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

models = {}

for name, config in model_configs.items():

    print("\n" + "=" * 50)
    print("TRAINING:", name.upper())
    print("=" * 50)

    features = (
        config["text"]
        + config["categorical"]
        + config["numeric"]
    )

    X_train = train[features]
    X_test = test[features]

    y_train = train[config["target"]]
    y_test = test[config["target"]]

    model = build_model(
        config["text"],
        config["categorical"],
        config["numeric"]
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    predictions = np.clip(predictions, 0, 100)

    mae = mean_absolute_error(
        y_test, predictions
    )

    r2 = r2_score(
        y_test, predictions
    )

    print("MAE:", round(mae, 3))
    print("R2 Score:", round(r2, 4))

    models[name] = model


# --------------------------------------------------
# 10. SAVE TRAINED MODELS
# --------------------------------------------------

model_path = OUTPUT / "pathpilot_compatibility_models.joblib"

joblib.dump(models, model_path)

print("\n" + "=" * 50)
print("ALL MODELS TRAINED SUCCESSFULLY!")
print("=" * 50)

print("Saved model:", model_path)
