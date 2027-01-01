import os
import sys
import time
import shutil
import requests
import uvicorn

from pathlib import Path
from uuid import uuid4
from threading import Lock
from types import SimpleNamespace
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "third_party/Smalltalk-KG"

DATA = Path(os.environ.get("AELOS_DATA", ROOT / "memory/data/basic")).resolve()
DATA.mkdir(parents=True, exist_ok=True)

CONFIGS = DATA / "configs"

if not CONFIGS.exists():
    shutil.copytree(REPO / "configs", CONFIGS)

sys.path.insert(0, str(REPO))
LONGTERM = Path(os.environ.get("AELOS_LONGTERM",(DATA if "AELOS_DATA" in os.environ else ROOT / "memory/data") / "longterm.sqlite")).resolve()
LONGTERM.parent.mkdir(parents=True,exist_ok=True)
os.chdir(REPO)

from src.kg_pipeline.smalltalk_runtime import (
    SmalltalkRuntime,
    SmalltalkTurnInput
)

from src.kg_store.backends.rdflib_store import (
    RDFLibSQLiteStore
)

MODEL = "qwen3.5:4b"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

REPLY_LANGUAGES = {
    "en": "English",
    "zh": "Chinese",
    "nl": "Dutch",
    "de": "German",
    "fr": "French",
    "ja": "Japanese",
    "es": "Spanish",
}

# =========================
# Local LLM adapter
# =========================

class LocalCompletions:

    def __init__(self):
        self.last = {}
        self.language = None

    def create(self, model, messages,
               temperature=0.6, **kwargs):

        start = time.perf_counter()

        messages = [dict(message) for message in messages]
        system = messages[0]
        if self.language:
            system["content"] = system["content"].replace(
                "Answer in the same language as the user message.",
                f"Write the entire reply in {self.language}.",
            )
        else:
            system["content"] += "\nIgnore the language of the knowledge graph when selecting the reply language."

        response = requests.post(
            OLLAMA_URL,
            json={
                "model": model,
                "messages": messages,
                "stream": False,
                "think": False,
                "keep_alive": "30m",
                "options": {
                    "temperature": temperature,
                    "num_predict": 192,
                    "num_ctx": 8192,
                    "seed": 42
                }
            },
            timeout=120
        )

        response.raise_for_status()
        result = response.json()

        reply = result["message"]["content"].strip()

        if not reply or result.get("done_reason") != "stop":
            raise RuntimeError("Incomplete LLM response")

        self.last = {
            "latency_s": time.perf_counter() - start,
            "generated_tokens": result.get("eval_count")
        }

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=reply
                    )
                )
            ]
        )

# =========================
# Persistent Smalltalk-KG
# =========================

store = RDFLibSQLiteStore(
    str(DATA / "kg_store.nq"),
    persist=True,
    logs_path=str(DATA / "store.ndjson")
)

runtime = SmalltalkRuntime(
    store=store,
    configs_dir=str(CONFIGS),
    openai_model=None
)

from fusion import Fusion
from longterm.api import attach
from longterm.extract import rules
from longterm.personal import extract as personal_extract
runtime.fusion = Fusion(LONGTERM,rules if os.environ.get("AELOS_EXTRACTOR")=="rules" else personal_extract)
adapter = LocalCompletions()

runtime.openai_model = MODEL
runtime._client = SimpleNamespace(
    chat=SimpleNamespace(
        completions=adapter
    )
)

# =========================
# HTTP API
# =========================

app = FastAPI(
    title="Aelos Smalltalk-KG Memory Server",
    version="1.0"
)

lock = Lock()
attach(app,LONGTERM,shared_memory=runtime.fusion.memory,shared_lock=lock)

class ChatRequest(BaseModel):
    person_id: str = Field(
        pattern=r"^p-[A-Za-z0-9-]+$"
    )
    session_id: str = Field(
        min_length=1, max_length=128
    )
    text: str = Field(
        min_length=1, max_length=4000
    )
    lang: str = "auto"


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL,
        "longterm": str(LONGTERM),
        "memory": "aelos-field-v2",
        "store": str(DATA / "kg_store.nq")
    }


@app.post("/chat")
def chat(request: ChatRequest):

    with lock:

        start = time.perf_counter()
        adapter.last = {}
        # The request lock covers both setting the language and generating the reply.
        code = request.lang.strip().lower().replace("_", "-").split("-")[0]
        adapter.language = (
            REPLY_LANGUAGES.get(code) if "lang" in request.model_fields_set else None
        )

        turn_id = f"t-{uuid4().hex}"

        output = runtime.handle_turn(
            SmalltalkTurnInput(
                person_id=request.person_id,
                session_id=(
                    request.person_id + "/"
                    + request.session_id
                ),
                turn_id=turn_id,
                text=request.text,
                lang=request.lang,
                timestamp=datetime.now(
                    timezone.utc
                ).isoformat()
            )
        )

        if not output.episode_id:
            raise HTTPException(422, "Invalid episode")
        if output.kg_context["decision"]["event"] != "chat" or output.kg_context.get("reply_source")=="memory":
            adapter.last = {"latency_s": 0.0}
        if not adapter.last:
            raise HTTPException(
                status_code=502,
                detail=(
                    "LLM generation failed. "
                    "Memory may already have been written."
                )
            )

        total = time.perf_counter() - start

        result = {
            "reply": output.reply_text,
            "memory_write": output.kg_context.get("memory_write"),
            "memory_evidence": output.kg_context.get("memory_evidence",[]),
            "decision": output.kg_context["decision"],
            "restrictions": output.kg_context["restrictions"],
            "episode_id": output.episode_id,
            "person_id": request.person_id,
            "turn_id": turn_id,
            "profile": output.kg_context.get(
                "profile", {}
            ),
            "stable_facts": output.kg_context.get(
                "stable_facts", []
            ),
            "topics": output.kg_context.get(
                "topics", []
            ),
            "performance": {
                "llm_s": adapter.last["latency_s"],
                "total_s": total,
                "other_s": (
                    total - adapter.last["latency_s"]
                )
            }
        }

        print(
            f"[TURN] {turn_id} | "
            f"{request.person_id} | "
            f"{total:.3f}s",
            flush=True
        )

        return result


if __name__ == "__main__":

    print("Smalltalk-KG Memory Server")
    print("Model:", MODEL)
    print("Store:", DATA / "kg_store.nq")
    print("API: http://127.0.0.1:8765")

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8765,
        workers=1
    )
