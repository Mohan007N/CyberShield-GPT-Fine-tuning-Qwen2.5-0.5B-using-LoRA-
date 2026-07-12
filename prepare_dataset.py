from datasets import load_dataset
from transformers import AutoTokenizer

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained("./qwen_model")

print("Loading cleaned dataset...")

dataset = load_dataset(
    "json",
    data_files="datasets/cybersecurity_clean.jsonl"
)["train"]


def format_chat(example):

    messages = [
        {
            "role": "system",
            "content": example["system"]
        },
        {
            "role": "user",
            "content": example["user"]
        },
        {
            "role": "assistant",
            "content": example["assistant"]
        }
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )

    return {"text": text}


print("Formatting dataset...")

formatted = dataset.map(format_chat)

formatted.to_json(
    "datasets/cybersecurity_formatted.jsonl"
)

print("\nDone!")
print(formatted[0]["text"])