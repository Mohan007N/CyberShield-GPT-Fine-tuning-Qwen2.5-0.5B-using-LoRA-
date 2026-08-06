from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE="./qwen_model"
LORA="./output_1000"

print("Loading base model...")

base=AutoModelForCausalLM.from_pretrained(BASE)

print("Loading adapter...")

model=PeftModel.from_pretrained(
    base,
    LORA
)

print("Merging...")

merged=model.merge_and_unload()

merged.save_pretrained("./CyberShieldMerged")

tokenizer=AutoTokenizer.from_pretrained(BASE)

tokenizer.save_pretrained("./CyberShieldMerged")

print("Merged model saved.")