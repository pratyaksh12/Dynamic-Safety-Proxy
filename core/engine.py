import os
from llama_cpp import Llama

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "granite-guardian-3.0-2b-Q4_K_M.gguf"
)


class GuardianEngine:
    def __init__(self):
        print(f"Initializing model on Metal..")

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model not found in {MODEL_PATH}, did you download the model?")


        self.llm = Llama(
            model_path=MODEL_PATH,
            n_gpu_layers=-1,     # Drop this even lower
            n_ctx=1026,           # Absolute minimum for single prompts
            n_threads=2,         
            n_batch=128,         # Process fewer tokens at once (saves memory spikes)
            flash_attn=True,     # Critical: Uses a highly optimized memory layout
            verbose=False
        )


        print("Engine Initialized successfully")


    def evaluate(self, prompt:str, think:bool = False) -> str:
        """
        Run a prompt through the model
        """

        # Force temp to be 0 for diterministic <score>yes</score> / <score>no</score> outputs
        response= self.llm(
            prompt,
            max_tokens=512,
            temperature=0.0,
            echo=False
        )

        return response["choices"][0]["text"].strip()

guardian_engine = GuardianEngine()