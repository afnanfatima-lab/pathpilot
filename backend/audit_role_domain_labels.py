
import json
import re
from pathlib import Path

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

role_gap_count = 0
domain_gap_count = 0

role_examples = []
domain_examples = []

for record in labels:

    profile_id = record["pair_id"].split("_", 1)[0]
    profile = profile_lookup.get(profile_id)

    if not profile:
        continue

    roles = profile.get("roles", [])
    domains = profile.get("domains", [])

    normalized_roles = [normalize(x) for x in roles]
    normalized_domains = [normalize(x) for x in domains]

    for gap in record.get("gaps", []):

        gap_normalized = normalize(gap)

        # Check exact role overlap
        if gap_normalized in normalized_roles:
            role_gap_count += 1

            if len(role_examples) < 10:
                role_examples.append({
                    "role": roles,
                    "gap": gap
                })

        # Check exact domain overlap
        if gap_normalized in normalized_domains:
            domain_gap_count += 1

            if len(domain_examples) < 10:
                domain_examples.append({
                    "domains": domains,
                    "gap": gap
                })


print("\n========== ROLE AND DOMAIN AUDIT ==========")

print("Exact role-gap overlaps:", role_gap_count)
print("Exact domain-gap overlaps:", domain_gap_count)

print("\n========== ROLE EXAMPLES ==========")

for item in role_examples:
    print(item)

print("\n========== DOMAIN EXAMPLES ==========")

for item in domain_examples:
    print(item)
