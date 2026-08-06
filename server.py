import os
import sys
import json
import torch
from http.server import HTTPServer, BaseHTTPRequestHandler
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

MODEL_PATH = "./qwen_model"
ADAPTER_PATH = "./output"
PORT = 8000

print("=" * 60)
print("[CyberShield-GPT] Initializing Server...")
print("=" * 60)

print("[1/3] Loading Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
tokenizer.pad_token = tokenizer.eos_token

print("[2/3] Loading Base Model...")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32
)

print("[3/3] Loading LoRA Adapter...")
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()

print("[CyberShield-GPT] Model loaded successfully into memory!\n")


class CyberShieldHandler(BaseHTTPRequestHandler):

    def log_message(self, format, *args):
        # Clean logging format
        print(f"[{self.log_date_time_string()}] {self.command} {self.path}")

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            
            static_file = os.path.join(os.path.dirname(__file__), "static", "index.html")
            if os.path.exists(static_file):
                with open(static_file, "rb") as f:
                    self.wfile.write(f.read())
            else:
                self.wfile.write(b"<h1>CyberShield SOC Web UI - Index missing</h1>")

        elif self.path == "/api/status":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            payload = {
                "status": "online",
                "model": "Qwen2.5-0.5B-Instruct",
                "adapter": "LoRA (CyberShield-GPT)",
                "device": "cpu"
            }
            self.wfile.write(json.dumps(payload).encode("utf-8"))

        else:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"404 Not Found")

    def do_POST(self):
        if self.path == "/api/chat":
            content_length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(content_length)

            try:
                data = json.loads(body.decode("utf-8"))
                question = data.get("question", "").strip()

                if not question:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"error": "Empty question"}).encode("utf-8"))
                    return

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
                        do_sample=True
                    )

                response_text = tokenizer.decode(
                    outputs[0][inputs.input_ids.shape[1]:],
                    skip_special_tokens=True
                )

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({
                    "question": question,
                    "response": response_text.strip()
                }).encode("utf-8"))

            except Exception as e:
                print(f"Error during inference: {e}")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()


def run_server():
    server_address = ("", PORT)
    httpd = HTTPServer(server_address, CyberShieldHandler)
    print(f"[CyberShield-GPT] SOC Server running at http://localhost:{PORT}")
    print("Press Ctrl+C to stop the server.")
    httpd.serve_forever()


if __name__ == "__main__":
    run_server()
