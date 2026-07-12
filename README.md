# 🛡️ CyberShield-GPT

CyberShield-GPT is a domain-specific Large Language Model built by fine-tuning **Qwen2.5-0.5B-Instruct** using **LoRA (Low-Rank Adaptation)** for cybersecurity question answering.

## Features

- Fine-tuned for cybersecurity
- LoRA-based efficient training
- CPU-compatible
- Built using Hugging Face Transformers
- Supports instruction-following

## Tech Stack

- Python
- PyTorch
- Transformers
- PEFT
- TRL
- Hugging Face Datasets

## Project Structure

```
CyberShield-GPT/
│
├── datasets/
├── qwen_model/
├── output/
├── download_model.py
├── download_dataset.py
├── prepare_dataset.py
├── clean_dataset.py
├── analyze_dataset.py
├── train.py
├── inference.py
└── README.md
```

## Training

Base Model:

- Qwen2.5-0.5B-Instruct

Method:

- LoRA

Dataset:

- Trendyol Cybersecurity Instruction Tuning Dataset

## Author

Mohana Krishnan