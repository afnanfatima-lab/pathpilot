
import json
import re
from pathlib import Path
from collections import Counter

DATASET_DIR = Path(__file__).resolve().parent / "datasets"


def load_json(filename):
    with open(DATASET_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)


labels = load_json("phase3_labels.json")
profiles = load_json("synthetic_profiles.json")

profile_lookup = {
    str(p["profile_id"]): p for p in profiles
}


def normalize(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


# Common equivalent skill names
aliases = {
    "spark": "apachespark",
    "apachespark": "apachespark",
    "nodejs": "nodejs",
    "node": "nodejs",
    "reactjs": "react",
    "react": "react",
    "postgres": "postgresql",
    "postgresql": "postgresql",
    "mongodb": "mongodb",
    "mongo": "mongodb",
    "javascript": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "ts": "typescript",
    "k8s": "kubernetes",
}


def canonical(label):
    key = normalize(label)
    return aliases.get(key, key)


# Broad categories: extend these lists as needed

TECHNICAL_SKILLS = {
    # Programming languages
    "python", "java", "javascript", "typescript", "dart",
    "kotlin", "swift", "golang", "c", "cpp", "csharp",

    # Libraries and frameworks
    "react", "angular", "nextjs", "nodejs", "reactnative",
    "springboot", "flutter", "dotnet", "dotnetcore",

    # Databases and data technologies
    "postgresql", "mysql", "mongodb", "sql", "redis",
    "kafka", "apachespark", "tableau",

    # Cloud and DevOps
    "aws", "azure", "gcp", "docker", "kubernetes",
    "terraform", "devops",

    # AI and data
    "pytorch", "tensorflow", "machinelearning",
    "deeplearning", "genai", "generativeai",
    "dataengineering", "dataanalysis", "datascience",

    # Development and engineering
    "frontenddevelopment", "backenddevelopment",
    "backendengineering", "softwaredevelopment",
    "fulstackdevelopment", "mobiledevelopment",
    "androiddevelopment", "embeddedsystems",
    "embeddedc", "rtos", "hardwaredesign",

    # Additional technologies, tools and platforms
    "excel", "salesforce", "sap", "jira", "vuejs",
    "jetpackcompose", "django", "graphql", "css",
    "firebase", "airflow", "linux", "dbt", "grpc",
    "figma", "workday", "hris", "hubspot", "erp",
    "googl eads".replace(" ", ""),
    "metaads", "pyspark", "databricks", "cicd",
    "dotnet", "dotnetcore", "redux", "snowflake",
    "androidsdk", "informatica", "ionicframework"
}

PROFESSIONAL_SKILLS = {
    "agile", "communication", "leadership",
    "problemsolving", "teamleadership",
    "negotiation", "screening", "lean",
    "abtesting", "roadmapping",
    "productstrategy", "marketingstrategy",
    "salesstrategy", "financialreporting",
    "compliance", "employee relations".replace(" ", "")
}

BUSINESS_SKILLS = {
    "leadgeneration", "revenuegrowth",
    "customerretention", "accountmanagement",
    "clientrelationshipmanagement",
    "customersupport", "customersuccess",
    "customersuccessmanagement",
    "businessdevelopment", "salesmanagement",
    "performancemarketing", "procurement",
    "supplychain", "supplychainmanagement",
    "operationsmanagement", "recruiting",
    "recruitment", "talentacquisition",
    "fundaccounting", "accounting", "finance",
    "legal", "legalcounsel", "hrops",
    "hroperations", "marketingstrategy",
    "financialmodeling", "seo",
    "productmanagement", "programmanagement",
    "projectmanagement",
    # Additional business and functional competencies
    "b2bsales", "digitalmarketing", "processoptimization",
    "processimprovement", "budgeting", "saasmetrics",
    "customeronboarding", "vendormanagement",
    "forecasting", "fpa", "sales", "enterprisesales",
    "financialanalysis", "userresearch", "contractmanagement",
    "riskmanagement", "contentstrategy", "customerstrategy",
    "legalresearch", "contractnegotiation", "sourcing",
    "costmanagement", "customersupportmanagement",
    "financialplanning", "logisticsmanagement",
    "socialmediamarketing", "inventorymanagement",
    "technicalproductmanagement", "talentstrategy"
}

JOB_ROLES = {
    "backendengineer", "frontendengineer",
    "fullstackengineer", "softwaredeveloper",
    "datascientist", "dataanalyst",
    "productmanager", "projectmanager",
    "cloudengineer", "businessanalyst",
    "accountmanager", "hrgeneralist",
    "customersuccessmanager",
    "devopsengineer", "uiengineer",
    "legalcounsel"
}

DOMAINS = {
    "fintech", "healthcare", "enterprisesaas",
    "ecommerce", "edtech", "education",
    "analytics", "developertools",
    "financialservices", "logistics",
    "travelarrangements",
    "saas", "hrtech", "manufacturing",
    "itservicesanditconsulting", "banking", "realestate"
}


def categorize(label):
    key = canonical(label)

    if key in TECHNICAL_SKILLS:
        return "technical_skill"

    if key in PROFESSIONAL_SKILLS:
        return "professional_skill"

    if key in BUSINESS_SKILLS:
        return "business_skill"

    if key in JOB_ROLES:
        return "job_role"

    if key in DOMAINS:
        return "domain"

    return "other"


cleaned_labels = []

removed_gaps = 0
affected_pairs = 0
category_counts = Counter()

for record in labels:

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

    original_gaps = record.get("gaps", [])

    valid_gaps = [
        gap for gap in original_gaps
        if canonical(gap) not in candidate_set
    ]

    removed = len(original_gaps) - len(valid_gaps)

    if removed:
        affected_pairs += 1
        removed_gaps += removed

    cleaned_record = record.copy()

    # Preserve original labels
    cleaned_record["original_matches"] = record.get("matches", [])
    cleaned_record["original_gaps"] = original_gaps

    # Add normalized labels and categories
    cleaned_record["categorized_matches"] = [
        {
            "label": item,
            "normalized": canonical(item),
            "category": categorize(item)
        }
        for item in record.get("matches", [])
    ]

    cleaned_record["categorized_gaps"] = [
        {
            "label": item,
            "normalized": canonical(item),
            "category": categorize(item)
        }
        for item in valid_gaps
    ]

    cleaned_record["gaps"] = valid_gaps

    for item in cleaned_record["categorized_matches"]:
        category_counts["match_" + item["category"]] += 1

    for item in cleaned_record["categorized_gaps"]:
        category_counts["gap_" + item["category"]] += 1

    cleaned_labels.append(cleaned_record)


output_file = DATASET_DIR / "phase3_labels_categorized.json"

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(cleaned_labels, f, indent=4, ensure_ascii=False)


print("\n========== CLEANING REPORT ==========")
print("Original labelled pairs:", len(labels))
print("Cleaned labelled pairs:", len(cleaned_labels))
print("Affected pairs:", affected_pairs)
print("Removed contradictory gaps:", removed_gaps)

print("\n========== CATEGORY COUNTS ==========")
for category, count in category_counts.most_common():
    print(category, ":", count)

print("\nSaved to:", output_file)


other_matches = Counter()
other_gaps = Counter()

for record in cleaned_labels:

    for item in record["categorized_matches"]:
        if item["category"] == "other":
            other_matches[item["label"]] += 1

    for item in record["categorized_gaps"]:
        if item["category"] == "other":
            other_gaps[item["label"]] += 1

print("\n========== TOP 50 OTHER MATCH LABELS ==========")
for label, count in other_matches.most_common(50):
    print(f"{label}: {count}")

print("\n========== TOP 50 OTHER GAP LABELS ==========")
for label, count in other_gaps.most_common(50):
    print(f"{label}: {count}")
