#!/usr/bin/env python3

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import argparse
from concurrent.futures import ThreadPoolExecutor
from aelos_motion import Gestures
from voice_endpoint import capture
import re
import subprocess
import tempfile
import time
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests
from mlx_audio.stt import load


# ==========================================
# Configuration
# ==========================================

ROBOT = os.environ.get("AELOS_ROBOT", "sunrise@192.168.178.92")
SSH_SOCKET = "/tmp/aelos_em_ssh.sock"

ASR_MODEL = "mlx-community/Qwen3-ASR-1.7B-8bit"
LLM_MODEL = "qwen3.5:4b"

SAMPLE_RATE = 16000
RECORD_SECONDS = 8

LANGUAGE_CODES = {
    "english": "en",
    "chinese": "zh",
    "dutch": "nl",
    "german": "de",
    "french": "fr",
    "japanese": "ja",
    "spanish": "es",
}
VOICE_PREFERENCES = {
    "en": "Samantha",
    "zh": "Tingting",
    "nl": "Xander",
    "de": "Anna",
    "fr": "Thomas",
    "ja": "Kyoko",
    "es": "Mónica",
}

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
        f'timeout -k 2 {RECORD_SECONDS}s parec '
        '--device=alsa_input.usb-Jieli_Technology_USB_Composite_Device_8936150C01105117-00.mono-fallback '
        '--raw --format=s16le '
        '--rate=16000 --channels=1 '
        '--latency-msec=50'
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=RECORD_SECONDS + 20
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

    detected = getattr(result, "language", None)
    if isinstance(detected, (list, tuple)):
        detected = detected[0] if detected else None

    label = (detected or "").strip().lower()
    code = re.split(r"[-_]", label, maxsplit=1)[0]
    language = LANGUAGE_CODES.get(label, code or "en")
    print(f"ASR language: {detected!r} -> {language}", flush=True)

    return result.text.strip(), language


# ==========================================
# Module 3: Knowledge Graph and Local LLM
# ==========================================

KG_URL = "http://127.0.0.1:8765/chat"

KG_PERSON_ID = os.environ.get(
    "AELOS_PERSON_ID",
    "p-robot-demo"
)

KG_SESSION_ID = "session-" + uuid.uuid4().hex


def generate_reply(user_text, language):

    print("KG person:", KG_PERSON_ID)
    print("KG session:", KG_SESSION_ID)

    try:
        response = requests.post(
            KG_URL,
            json={
                "person_id": KG_PERSON_ID,
                "session_id": KG_SESSION_ID,
                "text": user_text,
                "lang": language
            },
            timeout=150
        )

        response.raise_for_status()
        result = response.json()

    except requests.RequestException as exc:
        print("Memory server error:", exc)
        print("Skipping turn; no automatic retry.")
        return ""

    print("Episode:", result.get("episode_id"))
    print("Memory write:",result.get("memory_write",{}).get("state"))
    print("Evidence:",[e["dia_id"] for e in result.get("memory_evidence",[])])
    print("KG profile:", result.get("profile"))
    print("Decision:", result.get("decision"))
    print("Stable facts:", result.get("stable_facts"))

    print("Retrieved topics:", [
        t["topic_iri"]
        for t in result.get("topics", [])
    ])

    print("KG performance:", result["performance"])

    return result["reply"].strip()



# ==========================================
# Module 4: Local TTS
# ==========================================

@lru_cache(maxsize=None)
def choose_voice(language):
    output = subprocess.check_output(
        ["say", "-v", "?"], text=True, timeout=10
    )
    candidates = []
    for line in output.splitlines():
        match = re.match(r"^(.+?)\s+([a-z]{2,3})_[A-Za-z0-9_]+\s+#", line)
        if match and match[2] == language:
            candidates.append(match[1].strip())

    preferred = VOICE_PREFERENCES.get(language)
    for name in candidates:
        if preferred and (name == preferred or name.startswith(preferred + " (")):
            return name

    if candidates:
        return candidates[0]
    if language != "en":
        print(f"No installed TTS voice for {language}; using English.", flush=True)
        return choose_voice("en")
    return "Samantha"


def synthesize(text, language="en"):

    # Temporary file on Mac only.
    # Automatically deleted after synthesis.

    with tempfile.TemporaryDirectory(
        prefix="aelos_tts_"
    ) as directory:

        audio_file = Path(directory) / "speech.aiff"

        subprocess.run(
            [
                "say",
                "-v", choose_voice(language),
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
# Module 5: Robot Audio Output
# ==========================================

def play_audio(pcm):

    command = SSH + [
        'paplay --volume=65536 --raw --format=s16le '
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
# Module 6: Dialogue Manager
# ==========================================

def speak(text, language, gesture, controller):
    speech = synthesize(text,language)
    play_turn(speech,gesture,controller)

def play_turn(speech,gesture,controller):
    if not gesture:
        play_audio(speech)
        return
    # Keep the microphone closed until both channels finish.
    with ThreadPoolExecutor(max_workers=1) as pool:
        ack=pool.submit(controller.run,SSH,gesture)
        play_audio(speech)
        ack.result()

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--manual",
        action="store_true",
        help="Press Enter before every recording"
    )

    parser.add_argument("--gestures",action="store_true",help="Allow standing upper-body gestures")
    parser.add_argument("--turns",type=int,default=0,help="Limit recording windows (0 for continuous)")
    parser.add_argument("--fixed",action="store_true",help="Use legacy 8-second audio")
    parser.add_argument("--quiet-start",action="store_true")
    args = parser.parse_args()
    controller=Gestures(args.gestures)
    requests.get(KG_URL.rsplit("/",1)[0]+"/health",timeout=5).raise_for_status()

    turn = 0

    print("=" * 50)
    print("AELOS EM — LOCAL CONVERSATION")
    print("ASR:", ASR_MODEL)
    print("LLM:", LLM_MODEL)
    print("TTS: macOS say")
    print("Smalltalk-KG + SQLite + NetworkX")
    print("Press Ctrl+C to exit.")
    print("=" * 50)

    if not args.quiet_start:
        speak("你好，我是小乐。我们聊聊吧。","zh",controller.choose("你好"),controller)
    windows=0
    while not args.turns or windows<args.turns:
        windows+=1

        if args.manual:
            input("\nPress Enter to speak.")

        print("\nListening...", flush=True)

        t0 = time.perf_counter()

        audio = capture_audio() if args.fixed else capture(SSH)
        if not len(audio):
            print("No speech.")
            continue
        t1 = time.perf_counter()

        user_text, language = transcribe(audio)
        t2 = time.perf_counter()

        if not user_text:
            print("No speech recognized.")
            continue

        print("You:", user_text, flush=True)

        cleaned=user_text.strip(" ,.!，。！").lower()
        if cleaned in {"停止对话","结束对话","退出对话","end conversation","stop conversation"}:
            break
        if cleaned in {"不要动","停止动作","别动","stop moving"}:
            controller.enabled=False
            continue
        gesture=controller.choose(user_text)
        reply = generate_reply(user_text, language)
        t3 = time.perf_counter()

        if not reply:
            print("Skipping invalid reply.")
            continue

        print("Aelos:", reply, flush=True)

        speech = synthesize(reply, language)
        t4 = time.perf_counter()

        play_turn(speech,gesture,controller)
        t5 = time.perf_counter()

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
