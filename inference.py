import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("./qwen_model")

print("Loading base model...")
base_model = AutoModelForCausalLM.from_pretrained(
    "./qwen_model",
    torch_dtype=torch.float32
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(base_model, "./output")

print("CyberShield-GPT Ready!\n")

while True:
    question = input("You: ")

    if question.lower() in ["exit", "quit"]:
        break

    messages = [
        {"role": "system", "content": "You are CyberShield-GPT, an AI expert in cybersecurity, vulnerability remediation, and threat analysis."},
        {"role": "user", "content": question}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.7,
            do_sample=True,
        )

    response_text = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:],
        skip_special_tokens=True
    )

    print(f"\n🛡️ CyberShield-GPT:\n{response_text.strip()}\n")
    print("-" * 80)