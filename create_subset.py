# create_subset.py

input_file = "datasets/cybersecurity_formatted.jsonl"
output_file = "datasets/train_1000.jsonl"

with open(input_file, "r", encoding="utf-8") as f:
    lines = f.readlines()

with open(output_file, "w", encoding="utf-8") as f:
    f.writelines(lines[:1000])

print("1000 dataset created.")