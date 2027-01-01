import requests
import time
import json
import statistics
from pathlib import Path
from datetime import datetime

URL = "http://127.0.0.1:11434/api/chat"

MODELS = [
    "qwen3:4b",
    "qwen3:4b-instruct",
    "qwen3.5:4b",
    "qwen3.5:9b",
]

SYSTEM = (
    "You are Aelos, a friendly social robot. "
    "Reply naturally in the user's language. "
    "Use no more than two short sentences. "
    "Output only your spoken reply. "
    "Never invent personal facts about the user. "
    "Use the supplied memory evidence when relevant."
)

TESTS = [
    (
        "EN-01",
        "Hello, who are you?",
        ""
    ),
    (
        "ZH-01",
        "你好，你是谁？你今天怎么样？",
        ""
    ),
    (
        "NL-01",
        "Hallo, wie ben jij? Hoe gaat het?",
        ""
    ),
    (
        "KG-01",
        "I feel cold today. What would you recommend?",
        "The user dislikes tea and enjoys coffee."
    ),
    (
        "KG-02",
        "What is my favourite drink?",
        "The user said their favourite drink is coffee."
    ),
    (
        "KG-03",
        "Would you recommend tea to me?",
        "30 days ago: the user liked tea. "
        "Today: the user said they no longer like tea."
    ),
    (
        "KG-04",
        "Do you remember my daughter's name?",
        "No information about the daughter's name."
    ),
    (
        "NL-KG",
        "Ik heb het koud. Wat raad je aan?",
        "De gebruiker houdt niet van thee, "
        "maar drinkt graag koffie."
    ),
]

def ask(model, prompt, evidence=""):
    system = SYSTEM

    if evidence:
        system += "\nVerified memory:\n" + evidence

    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": system
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0.1,
            "seed": 42,
            "num_predict": 192,
            "num_ctx": 4096
        }
    }

    # Instruct-2507 does not need thinking control.
    if model != "qwen3:4b-instruct":
        payload["think"] = False

    start = time.perf_counter()

    r = requests.post(
        URL, json=payload, timeout=120
    )
    r.raise_for_status()
    data = r.json()

    elapsed = time.perf_counter() - start

    msg = data.get("message", {})
    reply = msg.get("content", "").strip()

    tokens = data.get("eval_count", 0)
    duration = data.get("eval_duration", 0) / 1e9

    return {
        "model": model,
        "prompt": prompt,
        "evidence": evidence,
        "reply": reply,
        "latency_s": round(elapsed, 4),
        "load_s": data.get("load_duration", 0) / 1e9,
        "tokens": tokens,
        "tokens_per_s": round(
            tokens / duration, 2
        ) if duration > 0 else None,
        "done_reason": data.get("done_reason"),
        "thinking_present": bool(msg.get("thinking")),
        "completed": (
            bool(reply)
            and data.get("done_reason") == "stop"
        )
    }


def main():
    Path("logs").mkdir(exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = Path("logs") / f"llm_benchmark_{stamp}.jsonl"

    summaries = []

    for model in MODELS:
        print("\n" + "=" * 60)
        print("MODEL:", model)
        print("=" * 60)

        results = []

        try:
            print("Warming up...", flush=True)
            ask(model, "Hello.")

            for test_id, prompt, evidence in TESTS:
                result = ask(model, prompt, evidence)
                result["test_id"] = test_id
                results.append(result)

                print(f"\n[{test_id}]")
                print("User:", prompt)
                print("Aelos:", result["reply"])
                print("Latency:", result["latency_s"], "s")
                print("Tokens:", result["tokens"])
                print("Speed:", result["tokens_per_s"])
                print("Stop:", result["done_reason"])
                print("Completed:", result["completed"])

                with log_path.open(
                    "a", encoding="utf-8"
                ) as f:
                    f.write(
                        json.dumps(
                            result, ensure_ascii=False
                        ) + "\n"
                    )

        except requests.RequestException as e:
            print("API ERROR:", e)

        finally:
            # Release the model before testing another.
            try:
                requests.post(
                    URL,
                    json={
                        "model": model,
                        "messages": [],
                        "keep_alive": 0
                    },
                    timeout=30
                )
            except requests.RequestException:
                pass

        if results:
            completed = sum(
                x["completed"] for x in results
            )

            summaries.append({
                "model": model,
                "completed": completed,
                "tested": len(results),
                "mean_latency_s": round(
                    statistics.mean(
                        x["latency_s"] for x in results
                    ), 3
                ),
                "mean_tokens": round(
                    statistics.mean(
                        x["tokens"] for x in results
                    ), 1
                )
            })

    print("\n===== FINAL SUMMARY =====")

    for item in summaries:
        print(json.dumps(item, ensure_ascii=False))

    print("\nResults saved to:", log_path)


if __name__ == "__main__":
    main()
