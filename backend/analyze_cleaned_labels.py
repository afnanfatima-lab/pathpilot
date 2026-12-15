
import json
import re
from pathlib import Path
from collections import Counter

DATASET_DIR = Path(__file__).resolve().parent / "datasets"

def load_json(filename):
    with open(DATASET_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)

labels = load_json("phase3_labels_cleaned.json")
profiles = load_json("synthetic_profiles.json")

profile_lookup = {
    str(p["profile_id"]): p for p in profiles
}

def normalize(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())

aliases = {
    "spark": "apachespark",
    "apachespark": "apachespark",
    "nodejs": "nodejs",
    "reactnative": "reactnative",
    "postgres": "postgresql",
}

def canonical(skill):
    key = normalize(skill)
    return aliases.get(key, key)


match_counter = Counter()
gap_counter = Counter()

remaining_contradictions = 0

for record in labels:

    match_counter.update(record.get("matches", []))
    gap_counter.update(record.get("gaps", []))

    profile_id = record["pair_id"].split("_", 1)[0]
    profile = profile_lookup.get(profile_id)

    if not profile:
        continue

    candidate_skills = (
        profile.get("skills_primary", [])
        + profile.get("skills_secondary", [])
    )

    candidate_set = {
        canonical(skill) for skill in candidate_skills
    }

    for gap in record.get("gaps", []):
        if canonical(gap) in candidate_set:
            remaining_contradictions += 1


print("\n========== CLEANED DATASET ANALYSIS ==========")

print("Total labelled pairs:", len(labels))
print("Unique match labels:", len(match_counter))
print("Unique gap labels:", len(gap_counter))

print("\nRemaining exact gap contradictions:",
      remaining_contradictions)

print("\n========== TOP 30 MATCH LABELS ==========")

for skill, count in match_counter.most_common(30):
    print(f"{skill}: {count}")

print("\n========== TOP 30 GAP LABELS ==========")

for skill, count in gap_counter.most_common(30):
    print(f"{skill}: {count}")
