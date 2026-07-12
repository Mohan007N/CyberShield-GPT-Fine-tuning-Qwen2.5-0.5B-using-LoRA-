import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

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

    prompt = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"

    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.7,
            do_sample=True,
        )

    answer = tokenizer.decode(output[0], skip_special_tokens=True)

    print("\nCyberShield-GPT:\n")
    print(answer)
    print("-" * 80)