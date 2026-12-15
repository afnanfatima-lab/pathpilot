
import json
import re
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent / "datasets"


def load_json(filename):
    with open(DATASET_DIR / filename, "r", encoding="utf-8") as file:
        return json.load(file)


labels = load_json("phase3_labels.json")
profiles = load_json("synthetic_profiles.json")

profile_lookup = {
    str(profile["profile_id"]): profile
    for profile in profiles
}


def normalize(text):
    return re.sub(r"[^a-z0-9]+", "", text.lower())


total_valid = 0
gap_contradictions = 0
match_not_found = 0

contradiction_examples = []
match_examples = []

for record in labels:

    profile_id = record["pair_id"].split("_", 1)[0]
    profile = profile_lookup.get(profile_id)

    if not profile:
        continue

    total_valid += 1

    candidate_skills = (
        profile.get("skills_primary", [])
        + profile.get("skills_secondary", [])
    )

    skill_set = {normalize(skill) for skill in candidate_skills}

    # Check whether labelled gaps already exist in the profile
    for gap in record.get("gaps", []):

        if normalize(gap) in skill_set:
            gap_contradictions += 1

            if len(contradiction_examples) < 10:
                contradiction_examples.append({
                    "profile": profile.get("roles"),
                    "gap": gap,
                    "candidate_skills": candidate_skills
                })

    # Check whether matches directly exist in candidate skills
    for match in record.get("matches", []):

        if normalize(match) not in skill_set:
            match_not_found += 1

            if len(match_examples) < 10:
                match_examples.append({
                    "profile": profile.get("roles"),
                    "match": match,
                    "candidate_skills": candidate_skills
                })


print("\n========== LABEL QUALITY AUDIT ==========")

print("Valid connected records:", total_valid)

print("Gaps already present in candidate skills:",
      gap_contradictions)

print("Matches not directly found in candidate skills:",
      match_not_found)

print("\n========== GAP CONTRADICTION EXAMPLES ==========")

for item in contradiction_examples:
    print("\nProfile:", item["profile"])
    print("Incorrectly labelled gap:", item["gap"])
    print("Candidate skills:", item["candidate_skills"])


print("\n========== MATCH INSPECTION EXAMPLES ==========")

for item in match_examples:
    print("\nProfile:", item["profile"])
    print("Match:", item["match"])
    print("Candidate skills:", item["candidate_skills"])
