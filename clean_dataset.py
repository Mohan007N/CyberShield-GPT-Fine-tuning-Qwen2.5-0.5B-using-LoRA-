from datasets import load_dataset
import json
import os

print("Loading dataset...")

dataset = load_dataset(
    "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset"
)

train = dataset["train"]

print(f"Original samples: {len(train)}")

clean_data = []
seen = set()

for row in train:

    system = (row.get("system") or "").strip()
    user = (row.get("user") or "").strip()
    assistant = (row.get("assistant") or "").strip()

    # Remove empty samples
    if not user or not assistant:
        continue

    # Remove duplicates
    key = (system, user, assistant)

    if key in seen:
        continue

    seen.add(key)

    clean_data.append({
        "system": system,
        "user": user,
        "assistant": assistant
    })

print(f"Clean samples: {len(clean_data)}")

# -----------------------------------
# Select first 2000 samples
# -----------------------------------

subset = clean_data[:2000]

print(f"Training subset: {len(subset)}")

os.makedirs("datasets", exist_ok=True)

output_file = "datasets/cybersecurity_clean.jsonl"

with open(output_file, "w", encoding="utf-8") as f:
    for row in subset:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("\nSaved successfully!")
print(output_file)