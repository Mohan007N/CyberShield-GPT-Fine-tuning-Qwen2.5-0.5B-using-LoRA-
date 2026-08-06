import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL="./qwen_model"
LORA="./output_1000"

tokenizer=AutoTokenizer.from_pretrained(BASE_MODEL)

base_model=AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float32
)

model=PeftModel.from_pretrained(base_model,LORA)

model.eval()

print("="*60)
print("CyberShield GPT v2")
print("="*60)

while True:

    question=input("\nYou : ")

    if question.lower()=="exit":
        break

    messages=[
        {"role":"user","content":question}
    ]

    prompt=tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs=tokenizer(
        prompt,
        return_tensors="pt"
    )

    with torch.no_grad():

        outputs=model.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )

    answer=tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    print("\nCyberShield:\n")
    print(answer)