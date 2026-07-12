from datasets import load_dataset

dataset = load_dataset(
    "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset"
)

print(dataset)

print("\nColumns:")
print(dataset["train"].column_names)

print("\nFirst Record:")
print(dataset["train"][0])

print("\nSecond Record:")
print(dataset["train"][1])