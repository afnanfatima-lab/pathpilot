
from huggingface_hub import hf_hub_download
from pathlib import Path
import shutil

DATASET_DIR = Path(__file__).resolve().parent / "datasets"
DATASET_DIR.mkdir(exist_ok=True)

FILES = [
    "phase3_labels.json",
    "gold_labels.json",
    "scraped_jobs.json",
    "synthetic_profiles.json"
]

for filename in FILES:
    print(f"\nDownloading {filename}...")

    downloaded_file = hf_hub_download(
        repo_id="jimyones/role-radar-dataset",
        filename=filename,
        repo_type="dataset"
    )

    destination = DATASET_DIR / filename
    shutil.copy2(downloaded_file, destination)

    print(f"Saved successfully: {destination}")

print("\nDataset download completed!")
