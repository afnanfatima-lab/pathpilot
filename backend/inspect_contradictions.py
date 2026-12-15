
import json
import csv
import re
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent / "datasets"

def load_json(filename):
    with open(DATASET_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)

labels = load_json("phase3_labels.json")
profiles = load_json("synthetic_profiles.json")
jobs = load_json("scraped_jobs.json")

profile_lookup = {
    str(p["profile_id"]): p for p in profiles
}

job_lookup = {
    j["id"]: j for j in jobs
}

def normalize(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())

# Basic aliases for known equivalent skill names
aliases = {
    "spark": "apachespark",
    "reactnative": "reactnative",
    "react native": "reactnative",
    "nodejs": "nodejs",
    "node.js": "nodejs",
    "postgres": "postgresql",
}

def canonical(skill):
    key = skill.lower().strip()
    return aliases.get(key, normalize(skill))

contradictions = []
affected_pairs = set()

for record in labels:

    profile_id, job_id = record["pair_id"].split("_", 1)

    profile = profile_lookup.get(profile_id)
    job = job_lookup.get(job_id)

    if not profile or not job:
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

            affected_pairs.add(record["pair_id"])

            contradictions.append({
                "pair_id": record["pair_id"],
                "candidate_role": ", ".join(profile.get("roles", [])),
                "job_title": job.get("title", ""),
                "contradictory_gap": gap,
                "candidate_skills": ", ".join(candidate_skills),
                "composite_score": record.get("composite")
            })

output_file = Path(__file__).resolve().parent / "gap_contradictions.csv"

with open(output_file, "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "pair_id",
            "candidate_role",
            "job_title",
            "contradictory_gap",
            "candidate_skills",
            "composite_score"
        ]
    )

    writer.writeheader()
    writer.writerows(contradictions)

print("\n========== CONTRADICTION REPORT ==========")
print("Total contradictory gap entries:", len(contradictions))
print("Unique affected candidate-job pairs:", len(affected_pairs))
print("Report saved to:", output_file)
