import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "./qwen_model"
LORA_MODEL = "./output_v2"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float32
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, LORA_MODEL)

model.eval()

questions = [
    "What is SQL Injection?",
    "Explain Cross Site Scripting.",
    "How does ransomware work?",
    "What is MITRE ATT&CK?",
    "Explain Zero Trust Security.",
    "Difference between IDS and IPS.",
    "How does phishing work?",
    "Explain CVE.",
    "Explain malware.",
    "How to secure REST APIs?"
]

for i, question in enumerate(questions):

    print("="*80)
    print(f"Question {i+1}")
    print(question)
    print("="*80)

    messages = [
        {"role":"user","content":question}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=250,
            temperature=0.7,
            do_sample=True
        )

    response = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    print(response)
    print()