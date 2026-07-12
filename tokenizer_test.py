from transformers import AutoTokenizer

print("Loading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    "./qwen_model",
    trust_remote_code=True
)

print("Tokenizer class:", tokenizer.__class__.__name__)
print("EOS:", tokenizer.eos_token)
print("PAD:", tokenizer.pad_token)

text = tokenizer("Hello CyberShield!")

print(text)