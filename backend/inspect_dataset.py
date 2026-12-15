
import json
from pathlib import Path

dataset_dir = Path(__file__).resolve().parent / "datasets"

for filename in [
    "scraped_jobs.json",
    "synthetic_profiles.json"
]:
    file_path = dataset_dir / filename

    print(f"\n{'=' * 50}")
    print("FILE:", filename)

    if not file_path.exists():
        print("ERROR: File not found!")
        continue

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    print("Data type:", type(data).__name__)

    if isinstance(data, dict):
        print("Top-level keys:", list(data.keys()))
        for key, value in data.items():
            print(f"\n{key}:")
            if isinstance(value, list):
                print("Records:", len(value))
                if value:
                    print("First record:", value[0])
            elif isinstance(value, dict):
                print("Keys:", list(value.keys())[:20])
            else:
                print(str(value)[:500])

    elif isinstance(data, list):
        print("Total records:", len(data))
        if data:
            print("First record:", data[0])

    print("=" * 50)

with open("datasets/phase3_labels_categorized.json", "r", encoding="utf-8") as f:
    labels = json.load(f)

print("\n" + "=" * 50)
print("LABEL DATASET")
print("=" * 50)
print("Total records:", len(labels))
print("Available fields:", list(labels[0].keys()))
print("\nSample record:")
print(json.dumps(labels[0], indent=2)[:3000])