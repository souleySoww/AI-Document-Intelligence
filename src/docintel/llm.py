"""Generate text with a local model served by Ollama."""

import json
import os
import urllib.request

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = os.getenv("DOCINTEL_LLM", "qwen3.5:2b-q4_K_M")

def build_payload(system, user, model=MODEL_NAME):
    """Build the request sent to Ollama."""
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 4096},
    }


def generate(system, user):
    """Return the answer of the model."""
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(build_payload(system, user)).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)["message"]["content"].strip()