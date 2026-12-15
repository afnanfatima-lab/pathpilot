
import json
from pathlib import Path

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

targets = [
    ("Fintech", "matches"),
    ("Product Management", "gaps"),
    ("Financial Services", "gaps"),
]

for target, category in targets:

    print("\n" + "=" * 65)
    print("INVESTIGATING:", target, "| CATEGORY:", category)
    print("=" * 65)

    shown = 0

    for record in labels:

        if target not in record.get(category, []):
            continue

        profile_id, job_id = record["pair_id"].split("_", 1)

        profile = profile_lookup.get(profile_id)
        job = job_lookup.get(job_id)

        if not profile or not job:
            continue

        print("\nPAIR ID:", record["pair_id"])

        print("\nLABEL INFORMATION:")
        print("Confidence:", record.get("confidence"))
        print("Label source:", record.get("label_source"))
        print("Skill score:", record.get("skills"))
        print("Seniority score:", record.get("seniority"))
        print("Domain score:", record.get("domain"))
        print("Composite score:", record.get("composite"))

        print("\nCANDIDATE:")
        print("Roles:", profile.get("roles"))
        print("Primary skills:", profile.get("skills_primary"))
        print("Secondary skills:", profile.get("skills_secondary"))
        print("Domains:", profile.get("domains"))
        print("Experience:", profile.get("experience_years"))

        print("\nJOB:")
        print("Title:", job.get("title"))
        print("Industry:", job.get("industry"))
        print("Job function:", job.get("job_function"))
        print("Role family:", job.get("role_family_hint"))

        print("\nJOB DESCRIPTION:")
        print(job.get("description", "")[:1800])

        shown += 1

        if shown == 2:
            break
