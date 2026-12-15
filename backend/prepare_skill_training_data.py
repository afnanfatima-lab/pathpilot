import json
import csv
from pathlib import Path
from collections import Counter

DATASET_DIR = Path("datasets")

with open(DATASET_DIR / "phase3_labels_categorized.json", encoding="utf-8") as f:
    labels = json.load(f)

with open(DATASET_DIR / "synthetic_profiles.json", encoding="utf-8") as f:
    profiles = json.load(f)

with open(DATASET_DIR / "scraped_jobs.json", encoding="utf-8") as f:
    jobs = json.load(f)

profile_map = {
    str(p["profile_id"]): p for p in profiles
}

job_map = {
    j["id"]: j for j in jobs
}

training_rows = []
conflicts_skipped = 0

for record in labels:

    profile_id, job_id = record["pair_id"].split("_", 1)

    profile = profile_map.get(profile_id)
    job = job_map.get(job_id)

    if not profile or not job:
        continue

    matches = record.get("categorized_matches", [])
    gaps = record.get("categorized_gaps", [])

    matched_skills = {
        item["normalized"]
        for item in matches
        if item.get("category") == "technical_skill"
    }

    missing_skills = {
        item["normalized"]
        for item in gaps
        if item.get("category") == "technical_skill"
    }

    conflicts = matched_skills & missing_skills
    conflicts_skipped += len(conflicts)

    matched_skills -= conflicts
    missing_skills -= conflicts

    candidate_skills = (
        profile.get("skills_primary", []) +
        profile.get("skills_secondary", [])
    )

    candidate_roles = profile.get("roles", [])
    candidate_domains = profile.get("domains", [])

    for skill in matched_skills:
        training_rows.append({
            "profile_id": profile_id,
            "pair_id": record["pair_id"],
            "candidate_skills": " | ".join(candidate_skills),
            "candidate_roles": " | ".join(candidate_roles),
            "candidate_domains": " | ".join(candidate_domains),
            "job_title": job.get("title", ""),
            "job_description": job.get("description", ""),
            "required_skill": skill,
            "target": 1
        })

    for skill in missing_skills:
        training_rows.append({
            "profile_id": profile_id,
            "pair_id": record["pair_id"],
            "candidate_skills": " | ".join(candidate_skills),
            "candidate_roles": " | ".join(candidate_roles),
            "candidate_domains": " | ".join(candidate_domains),
            "job_title": job.get("title", ""),
            "job_description": job.get("description", ""),
            "required_skill": skill,
            "target": 0
        })

output_file = DATASET_DIR / "pathpilot_skill_training_data.csv"

fieldnames = training_rows[0].keys()

with open(output_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(training_rows)

counts = Counter(row["target"] for row in training_rows)

print("\n========== SKILL TRAINING DATA ==========")
print("Total training examples:", len(training_rows))
print("Matched examples:", counts[1])
print("Missing examples:", counts[0])
print("Contradictory labels skipped:", conflicts_skipped)
print("Output file:", output_file)