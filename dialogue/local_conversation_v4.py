#!/usr/bin/env python3

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import requests
from mlx_audio.stt import load


# ==========================================
# Configuration
# ==========================================

ROBOT = "lemon@192.168.0.111"
SSH_SOCKET = "/tmp/aelos_ssh.sock"

ASR_MODEL = "mlx-community/Qwen3-ASR-1.7B-8bit"
LLM_MODEL = "qwen3.5:4b"

LLM_URL = "http://127.0.0.1:11434/api/chat"

SAMPLE_RATE = 16000
RECORD_SECONDS = 8

SYSTEM_PROMPT = (
    "You are Aelos, a friendly social robot. "
    "You enjoy natural everyday conversations. "
    "Reply warmly in the user's language. Respect explicit requests to switch languages. "
    "Use no more than two short sentences. "
    "Do not invent personal facts about the user. "
    "Return a JSON object with language and reply. Language must be the ISO 639-1 code of your reply. The reply field contains only the spoken response."
)

SSH = [
    "ssh", "-T",
    "-S", SSH_SOCKET,
    "-o", "BatchMode=yes",
    ROBOT
]


# ==========================================
# Module 1: Robot Audio Input
# ==========================================

def capture_audio():

    command = SSH + [
        f'timeout {RECORD_SECONDS}s parec '
        '--device=bluez_input.48_01_7E_D8_2D_DB.0 '
        '--raw --format=s16le '
        '--rate=16000 --channels=1 '
        '--latency-msec=50'
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=RECORD_SECONDS + 5
    )

    if result.returncode not in (0, 124):
        raise RuntimeError(
            result.stderr.decode(errors="replace")
        )

    pcm = result.stdout

    if not pcm or len(pcm) % 2:
        raise RuntimeError("Invalid PCM audio")

    audio = (
        np.frombuffer(pcm, dtype="<i2")
        .astype(np.float32) / 32768.0
    )

    print(
        f"Audio duration: "
        f"{len(audio) / SAMPLE_RATE:.2f} s",
        flush=True
    )

    return audio


# ==========================================
# Module 2: Local ASR
# ==========================================


ASR_ENGINE = None

def transcribe(audio):
    global ASR_ENGINE

    if ASR_ENGINE is None:
        print("Loading Qwen3-ASR...", flush=True)
        ASR_ENGINE = load(ASR_MODEL)
        print("ASR model ready.", flush=True)

    result = ASR_ENGINE.generate(
        audio,
        language=None
    )

    print("ASR language:", getattr(result, "language", None))

    return result.text.strip()


# ==========================================
# Module 3: Knowledge Graph Interface
# ==========================================

def retrieve_memory(user_text):

    # Reserved for Smalltalk-KG integration.
    # Currently no external memory is used.

    return ""


# ==========================================
# Module 4: Local LLM
# ==========================================


def generate_reply(messages):

    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": "30m",
        "format": {
            "type": "object",
            "properties": {
                "language": {"type": "string"},
                "reply": {"type": "string"}
            },
            "required": ["language", "reply"],
            "additionalProperties": False
        },
        "options": {
            "temperature": 0.1,
            "num_predict": 192,
            "num_ctx": 4096
        }
    }

    response = requests.post(
        LLM_URL,
        json=payload,
        timeout=120
    )

    response.raise_for_status()
    result = response.json()

    print("LLM stop reason:", result.get("done_reason"))
    print("Generated tokens:", result.get("eval_count"))

    if result.get("done_reason") != "stop":
        print("Incomplete LLM response.")
        return "", ""

    try:
        data = json.loads(result["message"]["content"])
        reply = data["reply"].strip()
        language = data["language"].strip().lower()
    except (ValueError, KeyError, TypeError, AttributeError):
        print("Invalid structured response.")
        return "", ""

    return reply, language


# ==========================================
# Module 5: Local TTS
# ==========================================


VOICE_PREFERENCES = {
    "en": "Samantha",
    "zh": "Tingting (中文（中国大陆）)",
    "nl": "Xander"
}

def choose_voice(language):

    language = language.lower().replace("_", "-")
    language = language.split("-")[0]

    output = subprocess.check_output(
        ["say", "-v", "?"],
        text=True
    )

    available = {}

    for line in output.splitlines():

        match = re.match(
            r"^(.+?)\s+([a-z]{2,3}_[A-Za-z0-9_]+)\s+#",
            line
        )

        if match:
            name, locale = match.groups()
            code = locale.split("_")[0]

            available.setdefault(code, []).append(
                name.strip()
            )

    candidates = available.get(language, [])

    preferred = os.environ.get(
        "AELOS_VOICE_" + language.upper(),
        VOICE_PREFERENCES.get(language, "")
    )

    if preferred in candidates:
        return preferred

    if candidates:
        return candidates[0]

    raise ValueError(
        f"No local TTS voice for language: {language}"
    )



def synthesize(text, language="en"):

    voice = choose_voice(language)

    print("TTS language:", language)
    print("TTS voice:", voice)


    # Temporary file on Mac only.
    # Automatically deleted after synthesis.

    with tempfile.TemporaryDirectory(
        prefix="aelos_tts_"
    ) as directory:

        audio_file = Path(directory) / "speech.aiff"

        subprocess.run(
            [
                "say",
                "-v", voice,
                "-r", os.environ.get("AELOS_RATE", "170"),
                "-o", str(audio_file),
                "--", text
            ],
            check=True,
            timeout=60
        )

        result = subprocess.run(
            [
                "/opt/anaconda3/envs/aelos/bin/ffmpeg",
                "-v", "error",
                "-i", str(audio_file),
                "-f", "s16le",
                "-ac", "1",
                "-ar", str(SAMPLE_RATE),
                "pipe:1"
            ],
            stdout=subprocess.PIPE,
            check=True,
            timeout=30
        )

        return result.stdout


# ==========================================
# Module 6: Robot Audio Output
# ==========================================

def play_audio(pcm):

    command = SSH + [
        'paplay --raw --format=s16le '
        '--rate=16000 --channels=1 '
        '--device="$(pactl get-default-sink)"'
    ]

    subprocess.run(
        command,
        input=pcm,
        check=True,
        timeout=60
    )


# ==========================================
# Module 7: Dialogue Manager
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manual",
        action="store_true",
        help="Press Enter before every recording"
    )

    args = parser.parse_args()

    history = []
    turn = 0

    print("=" * 50)
    print("AELOS LM — LOCAL CONVERSATION")
    print("ASR:", ASR_MODEL)
    print("LLM:", LLM_MODEL)
    print("TTS: macOS say")
    print("Knowledge Graph: disabled")
    print("Press Ctrl+C to exit.")
    print("=" * 50)

    greeting = (
        "Hello, I am Aelos. "
        "It is nice to meet you."
    )

    play_audio(synthesize(greeting))

    while True:

        if args.manual:
            input("\nPress Enter to speak.")

        print("\nListening...", flush=True)

        t0 = time.perf_counter()

        audio = capture_audio()
        t1 = time.perf_counter()

        user_text = transcribe(audio)
        t2 = time.perf_counter()

        if not user_text:
            print("No speech recognized.")
            continue

        print("You:", user_text, flush=True)

        # Reserved KG interface
        evidence = retrieve_memory(user_text)

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]

        if evidence:
            messages[0]["content"] += (
                "\nVerified memory:\n" + evidence
            )

        # Keep the latest six complete dialogue turns.
        messages.extend(history[-12:])

        messages.append({
            "role": "user",
            "content": user_text
        })

        reply, language = generate_reply(messages)
        t3 = time.perf_counter()

        if not reply:
            print("Skipping invalid reply.")
            continue

        print("Aelos:", reply, flush=True)

        try:
            speech = synthesize(reply, language)
        except ValueError as exc:
            print("TTS:", exc)
            continue
        t4 = time.perf_counter()

        play_audio(speech)
        t5 = time.perf_counter()

        history.extend([
            {
                "role": "user",
                "content": user_text
            },
            {
                "role": "assistant",
                "content": reply
            }
        ])

        history = history[-12:]

        turn += 1

        print("\n===== PERFORMANCE =====")
        print(f"Turn:       {turn}")
        print(f"Capture:    {t1-t0:.3f} s")
        print(f"ASR:        {t2-t1:.3f} s")
        print(f"LLM:        {t3-t2:.3f} s")
        print(f"TTS:        {t4-t3:.3f} s")
        print(f"Playback:   {t5-t4:.3f} s")
        print(f"Processing: {t4-t1:.3f} s")
        print(f"Full turn:  {t5-t0:.3f} s")
        print("=======================")


if __name__ == "__main__":

    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nConversation ended.")
