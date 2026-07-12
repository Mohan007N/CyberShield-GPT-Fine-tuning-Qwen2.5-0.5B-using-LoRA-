from datasets import load_dataset

print("Downloading Cybersecurity Dataset...")

dataset = load_dataset(
    "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset"
)

print(dataset)

dataset["train"].to_json(
    "datasets/cybersecurity_dataset.jsonl"
)

print("\nDataset saved successfully!")