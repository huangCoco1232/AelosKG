import os
os.environ["HF_HUB_OFFLINE"] = "1"

import subprocess
import time

import numpy as np
from mlx_audio.stt import load

ROBOT = "lemon@192.168.0.111"
SSH_SOCKET = "/tmp/aelos_ssh.sock"

MODEL = "mlx-community/Qwen3-ASR-1.7B-8bit"
SAMPLE_RATE = 16000
RECORD_SECONDS = 8

LANGUAGES = {
    "1": "English",
    "2": "Chinese",
    "3": "Dutch",
    "4": None,
}


def capture_audio():

    command = [
        "ssh", "-T",
        "-S", SSH_SOCKET,
        "-o", "BatchMode=yes",
        ROBOT,
        f'timeout {RECORD_SECONDS}s parec '
        '--device=bluez_input.48_01_7E_D8_2D_DB.0 '
        '--raw --format=s16le '
        '--rate=16000 --channels=1 '
        '--latency-msec=50'
    ]

    start = time.perf_counter()

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=RECORD_SECONDS + 5
    )

    elapsed = time.perf_counter() - start

    if result.returncode not in (0, 124):
        raise RuntimeError(
            result.stderr.decode(errors="replace")
        )

    pcm = result.stdout

    if not pcm or len(pcm) % 2:
        raise RuntimeError("Invalid PCM audio")

    samples = np.frombuffer(pcm, dtype="<i2")

    audio = samples.astype(np.float32) / 32768.0

    clipping = np.mean(
        (samples == -32768) | (samples == 32767)
    ) * 100

    print("\n===== Audio Capture =====")
    print(f"Capture time: {elapsed:.3f} s")
    print(f"Duration: {len(audio)/SAMPLE_RATE:.3f} s")
    print(f"RMS: {np.sqrt(np.mean(audio**2)):.6f}")
    print(f"Peak: {np.max(np.abs(audio)):.6f}")
    print(f"Clipping samples: {clipping:.4f}%")

    return audio


def main():

    print("Loading Qwen3-ASR...", flush=True)

    model = load(MODEL)

    print("Model ready.")
    print("All inference runs locally.")
    print("No intermediate audio files.")

    while True:

        print("\n1. English")
        print("2. Chinese")
        print("3. Dutch")
        print("4. Auto detection")
        print("q. Quit")

        choice = input("Select language: ").strip()

        if choice == "q":
            break

        if choice not in LANGUAGES:
            continue

        language = LANGUAGES[choice]

        input("Press Enter to start recording.")

        print("Speak now...", flush=True)

        audio = capture_audio()

        start = time.perf_counter()

        result = model.generate(
            audio,
            language=language
        )

        elapsed = time.perf_counter() - start

        print("\n===== Qwen3-ASR Result =====")
        print("Requested language:", language)
        print("Detected language:",
              getattr(result, "language", None))
        print("Text:", result.text)
        print(f"ASR latency: {elapsed:.3f} s")
        print(f"RTF: {elapsed/(len(audio)/SAMPLE_RATE):.4f}")


if __name__ == "__main__":

    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nASR experiment finished.")
