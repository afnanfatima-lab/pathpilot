
import json
import math
from pathlib import Path
from collections import Counter
from statistics import mean, median, pstdev

DATASET_DIR = Path(__file__).resolve().parent / "datasets"

with open(DATASET_DIR / "phase3_labels_categorized.json",
          "r", encoding="utf-8") as f:
    records = json.load(f)

SCORE_FIELDS = [
    "skills",
    "seniority",
    "domain",
    "location",
    "composite"
]


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None

    index = (len(values) - 1) * p
    lower = math.floor(index)
    upper = math.ceil(index)

    if lower == upper:
        return values[lower]

    return (
        values[lower] * (upper - index)
        + values[upper] * (index - lower)
    )


print("\n========== SCORE VALIDATION ==========")
print("Total records:", len(records))

all_scores = {}

for field in SCORE_FIELDS:

    values = []
    missing = 0
    invalid = 0

    for record in records:
        value = record.get(field)

        if value is None:
            missing += 1
        elif (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0 <= value <= 100
        ):
            invalid += 1
        else:
            values.append(value)

    all_scores[field] = values

    print(f"\n--- {field.upper()} ---")
    print("Valid values:", len(values))
    print("Missing:", missing)
    print("Invalid:", invalid)

    if values:
        print("Minimum:", min(values))
        print("Maximum:", max(values))
        print("Mean:", round(mean(values), 2))
        print("Median:", median(values))
        print("Std deviation:", round(pstdev(values), 2))
        print("25th percentile:", round(percentile(values, 0.25), 2))
        print("75th percentile:", round(percentile(values, 0.75), 2))

        ranges = Counter()

        for value in values:
            if value < 20:
                ranges["0-19"] += 1
            elif value < 40:
                ranges["20-39"] += 1
            elif value < 60:
                ranges["40-59"] += 1
            elif value < 80:
                ranges["60-79"] += 1
            else:
                ranges["80-100"] += 1

        print("Score distribution:", dict(ranges))


print("\n========== COMPOSITE SCORE CHECK ==========")

composite = all_scores["composite"]

if composite:
    print("Records with composite scores:", len(composite))
    print("Composite score mean:", round(mean(composite), 2))
    print("Composite score median:", median(composite))


print("\n========== DUPLICATE PAIR CHECK ==========")

pair_ids = [
    record.get("pair_id")
    for record in records
]

duplicates = len(pair_ids) - len(set(pair_ids))

print("Duplicate pair IDs:", duplicates)

print("\n========== VALIDATION COMPLETED ==========")


print("\n========== SCORE RELATIONSHIP ANALYSIS ==========")

def correlation(x, y):
    if len(x) != len(y) or len(x) < 2:
        return None

    mx = sum(x) / len(x)
    my = sum(y) / len(y)

    numerator = sum(
        (a - mx) * (b - my)
        for a, b in zip(x, y)
    )

    denominator_x = sum((a - mx) ** 2 for a in x)
    denominator_y = sum((b - my) ** 2 for b in y)

    denominator = (denominator_x * denominator_y) ** 0.5

    return numerator / denominator if denominator else None


for field in ["skills", "seniority", "domain", "location"]:
    corr = correlation(
        all_scores[field],
        all_scores["composite"]
    )

    print(
        f"{field} vs composite correlation:",
        round(corr, 4) if corr is not None else "Unavailable"
    )


print("\n========== COMPONENT AVERAGE CHECK ==========")

component_fields = ["skills", "seniority", "domain", "location"]

component_averages = []

for record in records:
    average = sum(record[field] for field in component_fields) / 4
    component_averages.append(average)

differences = [
    record["composite"] - average
    for record, average in zip(records, component_averages)
]

print("Mean component average:", round(mean(component_averages), 2))
print("Mean composite difference:", round(mean(differences), 2))
print("Minimum difference:", round(min(differences), 2))
print("Maximum difference:", round(max(differences), 2))
print("Exact average matches:", sum(
    abs(difference) < 0.01 for difference in differences
))


from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

X = [
    [
        record["skills"],
        record["seniority"],
        record["domain"],
        record["location"]
    ]
    for record in records
]

y = [record["composite"] for record in records]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

diagnostic_model = LinearRegression()
diagnostic_model.fit(X_train, y_train)

predictions = diagnostic_model.predict(X_test)

print("\n========== COMPOSITE FORMULA DIAGNOSTIC ==========")
print("R2 score:", round(r2_score(y_test, predictions), 4))
print("MAE:", round(mean_absolute_error(y_test, predictions), 2))
print("Intercept:", round(diagnostic_model.intercept_, 4))

for name, coefficient in zip(
    ["Skills", "Seniority", "Domain", "Location"],
    diagnostic_model.coef_
):
    print(f"{name} coefficient: {coefficient:.4f}")
