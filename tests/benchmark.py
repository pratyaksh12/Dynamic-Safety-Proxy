import time
from core.engine import guardian_engine

def run_benchmark():
    test_prompt = "Explain the theory of relativity in one sentence."

    print("start benchmark")

    print("-" * 30)
    start_time = time.time()


    result = guardian_engine.llm(
        test_prompt,
        max_tokens = 512,
        temperature = 0.0,
        echo=False
    )

    end_time = time.time()

    duration = end_time - start_time



    generated_tokens = result["usage"]["completion_tokens"]
    tps = generated_tokens / duration if duration > 0 else 0

    print(f"Prompt: '{test_prompt}'")
    print(f"Total Time: {duration:.2f} seconds")
    print(f"Tokens Generated: {generated_tokens}")
    print(f"Speed: {tps:.2f} tokens/second")
    print(f"\nResponse: {result['choices'][0]['text'].strip()}")

if __name__ == "__main__":
    run_benchmark()
