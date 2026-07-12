from transformers import AutoModelForCausalLM

print("Loading model...")

model = AutoModelForCausalLM.from_pretrained("./qwen_model")

print("Model loaded successfully!")