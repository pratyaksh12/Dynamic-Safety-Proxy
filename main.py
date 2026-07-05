from enum import verify
from fastapi import FastAPI
from pydantic import BaseModel
from core.engine import guardian_engine

app = FastAPI(title="Dynamic Safety Proxy", version="0.1.0")

class PromptRequest(BaseModel):
    prompt:str


@app.get("/health")
def health_check():
    return {"status":"healthy","engine":"Metal Accelerated"}


@app.post("/test/eval")
def test_evaluation(request: PromptRequest):
    """
    Temp endpoint to test raw prompts against the engine
    """

    print(f"Recieved Prompt: {request.prompt}")

    # Send the prompt to the model
    result = guardian_engine.evaluate(request.prompt)

    return{
        "original_prompt": request.prompt,
        "raw_result":result
    }