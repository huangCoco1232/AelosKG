import os
import subprocess
import time
import numpy as np
import mlx_whisper

os.environ["HF_HUB_OFFLINE"] = "1"

ROBOT = "lemon@192.168.0.111"
SSH_SOCKET = "/tmp/aelos_ssh.sock"

MODEL = "mlx-community/whisper-small-mlx"

SAMPLE_RATE = 16000
RECORD_SECONDS = 8

LANGUAGES = {
    "1": "en",
    "2": "zh",
    "3": "nl",
    "4": None,
}


def capture_audio():
    command = [
        "ssh",
        "-T",
        "-S", SSH_SOCKET,
        "-o", "BatchMode=yes",
        ROBOT,
        f'timeout {RECORD_SECONDS}s parec '
        '--device="$(pactl get-default-source)" '
        '--raw '
        '--format=s16le '
        '--rate=16000 '
        '--channels=1 '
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

    audio = (
        np.frombuffer(pcm, dtype="<i2")
        .astype(np.float32) / 32768.0
    )

    duration = len(audio) / SAMPLE_RATE

    rms = np.sqrt(np.mean(audio ** 2))
    peak = np.max(np.abs(audio))

    print("\n===== Audio Capture =====")
    print(f"Capture wall time: {elapsed:.3f} s")
    print(f"Audio duration: {duration:.3f} s")
    print(f"Audio bytes: {len(pcm)}")
    print(f"RMS: {rms:.6f}")
    print(f"Peak: {peak:.6f}")

    return audio


def transcribe(audio, language=None):
    start = time.perf_counter()

    result = mlx_whisper.transcribe(
        audio,
        path_or_hf_repo=MODEL,
        language=language,
        task="transcribe",
        temperature=0.0,
        verbose=None,
        condition_on_previous_text=False
    )

    elapsed = time.perf_counter() - start
    duration = len(audio) / SAMPLE_RATE

    print("\n===== ASR Result =====")
    print("Detected language:", result.get("language"))
    print("Text:", result["text"].strip())
    print(f"ASR latency: {elapsed:.3f} s")
    print(f"RTF: {elapsed / duration:.4f}")

    for seg in result.get("segments", []):
        print(
            f"[{seg['start']:.2f} - {seg['end']:.2f}] "
            f"{seg['text']}"
        )
        print(
            "  Average log probability:",
            seg.get("avg_logprob")
        )
        print(
            "  No speech probability:",
            seg.get("no_speech_prob")
        )

    return result


def main():
    print("Aelos LM — Local Multilingual ASR")
    print("No intermediate audio files.")
    print("All ASR inference runs on Mac.")

    while True:
        print("\n===== Language Selection =====")
        print("1. English")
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

        transcribe(audio, language)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nASR test finished.")
