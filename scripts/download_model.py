import os
from huggingface_hub import hf_hub_download

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)),"models")
os.makedirs(MODEL_DIR, exist_ok=True)


REPO_ID = "Creed-Space/granite-guardian-3.0-2b-GGUF"
FILENAME = "granite-guardian-3.0-2b-Q4_K_M.gguf"

print(f"Downloading {FILENAME} to {MODEL_DIR}.")

model_path = hf_hub_download(
    repo_id=REPO_ID,
    filename=FILENAME,
    local_dir=MODEL_DIR,
)

print("model downloaded!")