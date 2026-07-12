from datasets import load_dataset

dataset = load_dataset(
    "Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset"
)

train = dataset["train"]

print("=" * 50)
print("Total samples:", len(train))
print("=" * 50)

empty = 0
max_len = 0
total_len = 0

for row in train:

    user = row.get("user") or ""
    assistant = row.get("assistant") or ""

    if user.strip() == "" or assistant.strip() == "":
        empty += 1

    length = len(assistant)

    total_len += length

    if length > max_len:
        max_len = length

print("Empty samples :", empty)
print("Longest assistant response :", max_len)
print("Average assistant response :", total_len // len(train))