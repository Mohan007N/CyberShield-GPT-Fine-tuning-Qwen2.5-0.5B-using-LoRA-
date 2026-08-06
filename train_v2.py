import os
import torch
from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)

from peft import (
    LoraConfig,
    get_peft_model
)

# ==========================
# Configuration
# ==========================

MODEL_PATH = "./qwen_model"
TRAIN_DATA = "datasets/train_1000.jsonl"
OUTPUT_DIR = "./output_1000"
MAX_LENGTH = 512

# ==========================
# Load Tokenizer
# ==========================

print("="*60)
print("Loading Tokenizer...")
print("="*60)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True
)

tokenizer.pad_token = tokenizer.eos_token

# ==========================
# Load Model
# ==========================

print("="*60)
print("Loading Base Model...")
print("="*60)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32
)

# ==========================
# LoRA
# ==========================

print("="*60)
print("Applying LoRA...")
print("="*60)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj"
    ]
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ==========================
# Load Dataset
# ==========================

print("="*60)
print("Loading Dataset...")
print("="*60)

dataset = load_dataset(
    "json",
    data_files=TRAIN_DATA
)["train"]

print(dataset)

# ==========================
# Train / Validation Split
# ==========================

dataset = dataset.train_test_split(
    test_size=0.1,
    seed=42
)

train_dataset = dataset["train"]
eval_dataset = dataset["test"]

print("Train:", len(train_dataset))
print("Validation:", len(eval_dataset))

# ==========================
# Tokenization
# ==========================

def tokenize(example):
    res = tokenizer(
        example["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding="max_length"
    )
    res["labels"] = res["input_ids"].copy()
    return res

print("Tokenizing...")

train_dataset = train_dataset.map(tokenize)
eval_dataset = eval_dataset.map(tokenize)

train_dataset.set_format(
    type="torch",
    columns=[
        "input_ids",
        "attention_mask",
        "labels"
    ]
)

eval_dataset.set_format(
    type="torch",
    columns=[
        "input_ids",
        "attention_mask",
        "labels"
    ]
)

# ==========================
# Data Collator
# ==========================

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

# ==========================
# Training Arguments
# ==========================

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=1e-4,
    weight_decay=0.01,
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="epoch",
    load_best_model_at_end=False,
    save_total_limit=1,
    remove_unused_columns=False,
    report_to="tensorboard",
    dataloader_num_workers=0,
    dataloader_pin_memory=False
)

# ==========================
# Trainer
# ==========================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    processing_class=tokenizer,
    data_collator=data_collator
)

# ==========================
# Training
# ==========================

print("="*60)
print("Starting Training...")
print("="*60)

trainer.train()

# ==========================
# Save
# ==========================

print("="*60)
print("Saving Model...")
print("="*60)

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("="*60)
print("Training Completed Successfully!")
print("="*60)