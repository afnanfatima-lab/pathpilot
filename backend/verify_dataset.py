import json
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent / "datasets"

def load_json(filename):
    with open(DATASET_DIR / filename, "r", encoding="utf-8") as file:
        return json.load(file)

labels = load_json("phase3_labels.json")
jobs = load_json("scraped_jobs.json")
profiles = load_json("synthetic_profiles.json")

job_lookup = {job["id"]: job for job in jobs}
profile_lookup = {str(profile["profile_id"]): profile for profile in profiles}

valid_pairs = 0
missing_profiles = 0
missing_jobs = 0

for record in labels:
    profile_id, job_id = record["pair_id"].split("_", 1)

    profile = profile_lookup.get(profile_id)
    job = job_lookup.get(job_id)

    if profile is None:
        missing_profiles += 1

    if job is None:
        missing_jobs += 1

    if profile and job:
        valid_pairs += 1

print("\n========== DATASET CONNECTION REPORT ==========")
print("Total labelled pairs:", len(labels))
print("Successfully connected pairs:", valid_pairs)
print("Missing profiles:", missing_profiles)
print("Missing jobs:", missing_jobs)

print("\n========== SAMPLE CONNECTED RECORDS ==========")

shown = 0

for record in labels:
    profile_id, job_id = record["pair_id"].split("_", 1)

    profile = profile_lookup.get(profile_id)
    job = job_lookup.get(job_id)

    if profile and job:
        print("\nCandidate:", profile["roles"])
        print("Candidate skills:", profile["skills_primary"] + profile["skills_secondary"])
        print("Job title:", job["title"])
        print("Job description:", job["description"][:300])
        print("Labelled matches:", record["matches"])
        print("Labelled gaps:", record["gaps"])

        shown += 1

    if shown == 3:
        break

print("\n========== COMPLETE DATASET STRUCTURE ==========")

for record in labels:
    profile_id, job_id = record["pair_id"].split("_", 1)

    profile = profile_lookup.get(profile_id)
    job = job_lookup.get(job_id)

    if profile and job:
        print("\nLABEL RECORD:")
        print(json.dumps(record, indent=4))

        print("\nPROFILE RECORD:")
        print(json.dumps(profile, indent=4))

        print("\nJOB RECORD:")
        print(json.dumps(job, indent=4))

        break