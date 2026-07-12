import json

input_file = "datasets/cybersecurity_formatted.jsonl"
output_file = "datasets/train_100.jsonl"

with open(input_file, "r", encoding="utf-8") as f:
    lines = f.readlines()

with open(output_file, "w", encoding="utf-8") as f:
    f.writelines(lines[:100])

print("Created training subset with 100 samples.")