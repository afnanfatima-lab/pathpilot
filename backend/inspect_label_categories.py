
import json
from pathlib import Path
from collections import defaultdict

DATASET_DIR = Path(__file__).resolve().parent / "datasets"

def load_json(filename):
    with open(DATASET_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)

labels = load_json("phase3_labels_cleaned.json")
profiles = load_json("synthetic_profiles.json")
jobs = load_json("scraped_jobs.json")

profile_lookup = {
    str(p["profile_id"]): p for p in profiles
}

job_lookup = {
    j["id"]: j for j in jobs
}

# Collect examples for frequent labels
match_examples = defaultdict(list)
gap_examples = defaultdict(list)

for record in labels:

    profile_id, job_id = record["pair_id"].split("_", 1)

    profile = profile_lookup.get(profile_id)
    job = job_lookup.get(job_id)

    if not profile or not job:
        continue

    for label in record.get("matches", []):
        if len(match_examples[label]) < 2:
            match_examples[label].append({
                "role": profile.get("roles"),
                "job": job.get("title"),
                "skills": profile.get("skills_primary", [])
            })

    for label in record.get("gaps", []):
        if len(gap_examples[label]) < 2:
            gap_examples[label].append({
                "role": profile.get("roles"),
                "job": job.get("title"),
                "skills": profile.get("skills_primary", [])
            })


print("\n========== MATCH LABEL EXAMPLES ==========")

for label in [
    "Python",
    "Backend Engineer",
    "Fintech",
    "Agile",
    "CRM"
]:
    print("\nLABEL:", label)
    for example in match_examples[label]:
        print(example)


print("\n========== GAP LABEL EXAMPLES ==========")

for label in [
    "Java",
    "Frontend Development",
    "Product Management",
    "Financial Services"
]:
    print("\nLABEL:", label)
    for example in gap_examples[label]:
        print(example)
