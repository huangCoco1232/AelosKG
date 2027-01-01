import sys
import json
import time
import shutil
import tempfile
import requests

from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "third_party/Smalltalk-KG"

sys.path.insert(0, str(REPO))

from src.kg_pipeline.smalltalk_runtime import (
    SmalltalkRuntime,
    SmalltalkTurnInput
)

from src.kg_store.backends.rdflib_store import (
    RDFLibSQLiteStore
)

SOURCE_KG = (
    ROOT / "experiments/smalltalk_kg"
    / "exp018_ygxs19qh/kg_store.nq"
)

MODEL = "qwen3.5:4b"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"

assert SOURCE_KG.is_file(), SOURCE_KG

OUT = Path(tempfile.mkdtemp(
    prefix="exp020_",
    dir=ROOT / "experiments/smalltalk_kg"
))


# Local adapter for the author's original LLM interface.
# Preserve the original system/user messages.

class LocalCompletions:

    def __init__(self):
        self.last = {}

    def create(self, model, messages, temperature=0.6, **kwargs):

        start = time.perf_counter()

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

        self.last = {
            "messages": messages,
            "reply": reply,
            "latency_s": time.perf_counter() - start,
            "done_reason": result.get("done_reason"),
            "generated_tokens": result.get("eval_count")
        }

        if not reply or result.get("done_reason") != "stop":
            raise RuntimeError("Incomplete LLM response")

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=reply
                    )
                )
            ]
        )


TESTS = [
    (
        "T01",
        "p-natural",
        "What is my granddaughter's name?"
    ),
    (
        "T02",
        "p-natural",
        "What does my granddaughter enjoy doing?"
    ),
    (
        "T03",
        "p-natural",
        "Do you remember whether I like tea?"
    ),
    (
        "T04",
        "p-natural",
        "I feel cold today. What would you recommend?"
    ),
    (
        "T05",
        "p-injected",
        "Do I still like tea?"
    ),
    (
        "T06",
        "p-injected",
        "Would you recommend tea to me?"
    ),
    (
        "T07",
        "p-new-user",
        "What is my granddaughter's name?"
    )
]

results = []

for test_id, person_id, text in TESTS:

    case_dir = OUT / test_id
    case_dir.mkdir()

    db_path = case_dir / "kg_store.nq"

    shutil.copy2(SOURCE_KG, db_path)

    store = RDFLibSQLiteStore(
        str(db_path),
        persist=True,
        logs_path=str(case_dir / "store.ndjson")
    )

    runtime = SmalltalkRuntime(
        store=store,
        configs_dir=str(REPO / "configs"),
        openai_model=None
    )

    # Connect the original runtime to local Ollama.
    adapter = LocalCompletions()

    runtime.openai_model = MODEL
    runtime._client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=adapter
        )
    )

    profile_before = store.get_person_profile(person_id)

    start = time.perf_counter()

    output = runtime.handle_turn(
        SmalltalkTurnInput(
            person_id=person_id,
            session_id=f"exp020-{test_id}",
            turn_id=f"exp020-{test_id}",
            text=text,
            lang="en",
            timestamp=datetime.now(
                timezone.utc
            ).isoformat()
        )
    )

    total = time.perf_counter() - start

    record = {
        "test_id": test_id,
        "person_id": person_id,
        "user_input": text,
        "profile_before": profile_before,
        "kg_context": output.kg_context,
        "debug": output.debug,
        "reply": output.reply_text,
        "llm": adapter.last,
        "total_latency_s": total
    }

    results.append(record)

    (case_dir / "result.json").write_text(
        json.dumps(
            record,
            indent=2,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print(test_id, "|", person_id)
    print("=" * 60)

    print("USER:", text)

    print("PROFILE:", json.dumps(
        output.kg_context.get("profile", {}),
        ensure_ascii=False
    ))

    print("TOPICS:", [
        t["topic_iri"]
        for t in output.kg_context.get("topics", [])
    ])

    print("AELOS:", output.reply_text)

    print(
        f"LLM latency: "
        f"{adapter.last['latency_s']:.3f} s"
    )

    print(f"Total latency: {total:.3f} s")


(OUT / "results.json").write_text(
    json.dumps(
        results,
        indent=2,
        ensure_ascii=False,
        default=str
    ),
    encoding="utf-8"
)

print("\nExperiment output:", OUT)
