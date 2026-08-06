from huggingface_hub import HfApi

api = HfApi()

api.upload_folder(
    folder_path="output",
    repo_id="mohan188n/CyberShield-Qwen-0.5B-LoRA",
    repo_type="model",
)

print("✅ Upload completed successfully!")
