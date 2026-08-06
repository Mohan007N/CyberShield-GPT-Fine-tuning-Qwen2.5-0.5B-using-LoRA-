from transformers import AutoModelForCausalLM, AutoTokenizer
from optimum.quanto import quantize, qint8

print("Loading model...")

model=AutoModelForCausalLM.from_pretrained(
    "./CyberShieldMerged"
)

print("Quantizing...")

quantize(
    model,
    weights=qint8
)

model.save_pretrained("./CyberShieldMerged_INT8")

tokenizer=AutoTokenizer.from_pretrained(
    "./CyberShieldMerged"
)

tokenizer.save_pretrained(
    "./CyberShieldMerged_INT8"
)

print("Done.")