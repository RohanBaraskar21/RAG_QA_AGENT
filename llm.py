import os
from typing import List, Dict, Any, Optional
from openai import OpenAI

DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

def get_client(api_key: Optional[str] = None) -> OpenAI:
    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OpenAI API key is missing. Set OPENAI_API_KEY or provide in UI.")
    return OpenAI(api_key=key)

def chat_completion(messages: List[Dict[str, Any]], api_key: Optional[str] = None, model: Optional[str] = None, max_tokens: int = 1024) -> str:
    client = get_client(api_key)
    chosen_model = model or DEFAULT_MODEL
    resp = client.chat.completions.create(
        model=chosen_model,
        messages=messages,
        temperature=0.2,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content or ""

def build_system_prompt() -> str:
    return (
        "You are a helpful, precise AI agent. "
        "When you use provided context from documents and/or web snippets, cite them with [n] markers that map to Sources."
        "If you don't know, say so concisely."
    )
