import json
from pathlib import Path

DATASET_DIR = Path("datasets")

with open(DATASET_DIR / "phase3_labels_categorized.json", encoding="utf-8") as f:
    labels = json.load(f)

with open(DATASET_DIR / "synthetic_profiles.json", encoding="utf-8") as f:
    profiles = json.load(f)

with open(DATASET_DIR / "scraped_jobs.json", encoding="utf-8") as f:
    jobs = json.load(f)

profile_map = {str(p["profile_id"]): p for p in profiles}
job_map = {j["id"]: j for j in jobs}

from collections import Counter

match_counts = Counter()
gap_counts = Counter()

records_with_matches = 0
records_with_gaps = 0
records_with_both = 0
records_with_conflicts = 0
connected_records = 0

for record in labels:

    matches = record.get("categorized_matches", [])
    gaps = record.get("categorized_gaps", [])

    technical_matches = [
        item["normalized"] for item in matches
        if item.get("category") == "technical_skill"
    ]

    technical_gaps = [
        item["normalized"] for item in gaps
        if item.get("category") == "technical_skill"
    ]

    if not technical_matches and not technical_gaps:
        continue

    profile_id, job_id = record["pair_id"].split("_", 1)

    if profile_id not in profile_map or job_id not in job_map:
        continue

    connected_records += 1

    if technical_matches:
        records_with_matches += 1

    if technical_gaps:
        records_with_gaps += 1

    if technical_matches and technical_gaps:
        records_with_both += 1

    if set(technical_matches) & set(technical_gaps):
        records_with_conflicts += 1

    match_counts.update(technical_matches)
    gap_counts.update(technical_gaps)

print("\n========== DATASET VALIDATION ==========")
print("Connected records:", connected_records)
print("Records with matched skills:", records_with_matches)
print("Records with missing skills:", records_with_gaps)
print("Records with both:", records_with_both)
print("Records with contradictory labels:", records_with_conflicts)

print("\nTotal matched skill labels:", sum(match_counts.values()))
print("Total missing skill labels:", sum(gap_counts.values()))

print("\nUnique matched skills:", len(match_counts))
print("Unique missing skills:", len(gap_counts))

print("\nTop 20 matched skills:")
for skill, count in match_counts.most_common(20):
    print(skill, ":", count)

print("\nTop 20 missing skills:")
for skill, count in gap_counts.most_common(20):
    print(skill, ":", count)