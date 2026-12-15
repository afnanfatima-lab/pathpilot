
import json
import pandas as pd
from pathlib import Path

BASE = Path("datasets")

def load_json(filename):
    with open(BASE / filename, "r", encoding="utf-8") as f:
        return json.load(f)

profiles = load_json("synthetic_profiles.json")
jobs = load_json("scraped_jobs.json")
labels = load_json("phase3_labels_categorized.json")

# Create lookup dictionaries
profile_map = {str(p["profile_id"]): p for p in profiles}
job_map = {j["id"]: j for j in jobs}

rows = []
missing = 0

for label in labels:
    pair_id = label["pair_id"]

    # Example: 19_linkedin_4374745665
    profile_id, job_id = pair_id.split("_", 1)

    profile = profile_map.get(profile_id)
    job = job_map.get(job_id)

    if not profile or not job:
        missing += 1
        continue

    preferences = profile.get("preferences") or {}

    candidate_skills = (
        profile.get("skills_primary", [])
        + profile.get("skills_secondary", [])
    )

    rows.append({
        "pair_id": pair_id,

        # Candidate features
        "candidate_skills": " ".join(candidate_skills),
        "candidate_roles": " ".join(profile.get("roles", [])),
        "candidate_experience": profile.get("experience_years", 0),
        "candidate_seniority": profile.get("seniority", ""),
        "candidate_domains": " ".join(profile.get("domains", [])),
        "candidate_career_intent": profile.get("career_intent", ""),
        "preferred_locations": " ".join(preferences.get("locations", [])),
        "remote_preference": preferences.get("remote", False),

        # Job features
        "job_title": job.get("title", ""),
        "job_description": job.get("description", ""),
        "job_location": job.get("location", ""),
        "job_seniority": job.get("seniority_level", ""),
        "job_industry": job.get("industry", ""),
        "job_function": job.get("job_function", ""),
        "job_role_family": job.get("role_family_hint", ""),
        "job_domain": job.get("domain_hint") or "",
        "job_experience": job.get("experience_years_hint"),
        "job_remote": job.get("remote_hint", False),

        # Training targets
        "skills_score": label["skills"],
        "seniority_score": label["seniority"],
        "domain_score": label["domain"],
        "location_score": label["location"],
        "composite_score": label["composite"]
    })

df = pd.DataFrame(rows)

output = BASE / "pathpilot_training_data.csv"
df.to_csv(output, index=False, encoding="utf-8")

print("=" * 50)
print("PATHPILOT TRAINING DATA REPORT")
print("=" * 50)
print("Total labelled records:", len(labels))
print("Successfully prepared:", len(df))
print("Missing connections:", missing)
print("Number of columns:", len(df.columns))
print("Output:", output)
print("\nColumns:")
print(df.columns.tolist())
print("\nMissing values:")
print(df.isnull().sum().to_string())
print("\nSample:")
print(df.head(2).to_string())
