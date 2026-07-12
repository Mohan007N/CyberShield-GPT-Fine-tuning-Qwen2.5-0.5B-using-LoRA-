import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

from peft import LoraConfig, get_peft_model

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained("./qwen_model")

tokenizer.pad_token = tokenizer.eos_token

print("Loading model...")

model = AutoModelForCausalLM.from_pretrained(
    "./qwen_model",
    torch_dtype=torch.float32
)

print("Applying LoRA...")

config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj","k_proj","v_proj","o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, config)

model.print_trainable_parameters()

print("Loading dataset...")

dataset = load_dataset(
    "json",
    data_files="datasets/train_100.jsonl"
)["train"]

def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        max_length=512,
        padding="max_length",
    )

dataset = dataset.map(tokenize)

dataset.set_format(
    type="torch",
    columns=["input_ids", "attention_mask"]
)

training_args = TrainingArguments(
    output_dir="./output",
    overwrite_output_dir=True,
    num_train_epochs=1,
    per_device_train_batch_size=1,
    logging_steps=5,
    save_strategy="epoch",
    learning_rate=2e-4,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=DataCollatorForLanguageModeling(
        tokenizer,
        mlm=False
    ),
)

print("Starting training...")

trainer.train()

trainer.save_model("./output")

print("Done!")