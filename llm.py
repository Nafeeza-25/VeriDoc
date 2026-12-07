import json
import os
import time

import requests

import config


def answer_language(question):
    return "Tamil" if any("஀" <= c <= "௿" for c in question) else "English"


def build_user_message(question, hits):
    blocks = [f"[{i}] (source: {h.chunk.source})\n{h.chunk.text}" for i, h in enumerate(hits, 1)]
    return "Context passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nWrite the answer in {answer_language(question)}."


def call_gemini(system, user):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{config.GEMINI_MODEL}:generateContent"
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }
    r = requests.post(url, headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, json=body, timeout=60)
    r.raise_for_status()
    parts = r.json()["candidates"][0]["content"]["parts"]
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def call_groq(system, user):
    body = {
        "model": config.GROQ_MODEL,
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]},
        json=body,
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def call_ollama(system, user):
    body = {
        "model": config.OLLAMA_MODEL,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    r = requests.post("http://localhost:11434/api/chat", json=body, timeout=300)
    r.raise_for_status()
    return r.json()["message"]["content"]


PROVIDERS = {"gemini": call_gemini, "groq": call_groq, "ollama": call_ollama}


def parse(raw):
    start, end = raw.find("{"), raw.rfind("}")
    data = json.loads(raw[start:end + 1])
    return {
        "found": bool(data.get("found")),
        "answer": str(data.get("answer") or "").strip(),
        "source": data.get("source"),
        "quote": str(data.get("quote") or "").strip(),
    }


def generate(question, hits, retries=5):
    call = PROVIDERS[config.LLM_PROVIDER]
    user = build_user_message(question, hits)
    for attempt in range(retries):
        try:
            return parse(call(config.SYSTEM_PROMPT, user))
        except requests.HTTPError as error:
            if error.response.status_code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
            time.sleep(8 * (attempt + 1))
        except (ValueError, KeyError):
            if attempt == retries - 1:
                raise
