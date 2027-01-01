"""Windows EM voice client. Use Windows PowerShell 5.1 and Python 3.11."""
import getpass
import os
from pathlib import Path
import shlex
import subprocess
import time
import uuid

import numpy as np
import paramiko
import requests
from faster_whisper import WhisperModel
from voice_endpoint import REMOTE

BASE = "http://127.0.0.1:8765"
PLAY = 'paplay --raw --format=s16le --rate=16000 --channels=1 --device="$(pactl get-default-sink)"'
TTS = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$m = New-Object System.IO.MemoryStream
try {
    $v = $s.GetInstalledVoices() | Where-Object {
        $_.Enabled -and $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq $env:VOICE_LANG
    } | Select-Object -First 1
    if (!$v) { throw "Missing Windows SAPI voice for $env:VOICE_LANG" }
    $s.SelectVoice($v.VoiceInfo.Name)
    $f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
    $s.SetOutputToAudioStream($m, $f)
    $b = New-Object System.IO.MemoryStream
    [Console]::OpenStandardInput().CopyTo($b)
    $s.Speak([Text.Encoding]::UTF8.GetString($b.ToArray()))
    $s.SetOutputToNull()
    $pcm = $m.ToArray()
    [Console]::OpenStandardOutput().Write($pcm, 0, $pcm.Length)
} finally { $s.Dispose(); $m.Dispose() }
"""


def synthesize(text, lang):
    data = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", TTS],
        env=dict(os.environ, VOICE_LANG=lang), input=text.encode("utf-8"),
        stdout=subprocess.PIPE, check=True, timeout=90,
    ).stdout
    if not data or len(data) % 2:
        raise ValueError("Invalid synthesized PCM")
    return data


def remote(client, command, pcm=None):
    stdin, stdout, stderr = client.exec_command(command, timeout=60)
    if pcm:
        stdin.write(pcm)
        stdin.flush()
    stdin.channel.shutdown_write()
    data = stdout.read()
    if stdout.channel.recv_exit_status():
        raise RuntimeError(stderr.read().decode(errors="replace"))
    return data


def main():
    for attempt in range(60):
        try:
            health = requests.get(BASE + "/health", timeout=5)
            health.raise_for_status()
            if health.json().get("memory") != "aelos-field-v2":
                raise RuntimeError("Unexpected service on port 8765")
            break
        except requests.ConnectionError:
            if attempt == 59:
                raise
            time.sleep(1)
    user, host = os.environ["AELOS_ROBOT"].rsplit("@", 1)
    lang = os.getenv("AELOS_LANG", "zh")
    greeting = synthesize("你好，我是小乐。" if lang == "zh" else "Hello!", lang)
    model = WhisperModel(os.getenv("AELOS_ASR", "small"), device="cpu", compute_type="int8")
    session = uuid.uuid4().hex
    with paramiko.SSHClient() as client:
        client.load_host_keys(str(Path.home() / ".ssh" / "known_hosts"))
        client.connect(host, username=user, password=getpass.getpass("EM SSH password (Enter for key): ") or None, timeout=10)
        remote(client, PLAY, greeting)
        while True:
            if input("Enter to speak, q to exit: ").strip().lower() == "q":
                return
            raw = remote(client, "python3 -c " + shlex.quote(REMOTE))
            if not raw:
                print("No speech detected.")
                continue
            audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
            segments, _ = model.transcribe(audio, language=lang, beam_size=2)
            text = "".join(s.text for s in segments).strip()
            if not text:
                continue
            print("You:", text)
            response = requests.post(BASE + "/chat", json={
                "person_id": os.getenv("AELOS_PERSON_ID", "p-robot-demo"),
                "session_id": session, "text": text, "lang": lang,
            }, timeout=180)
            response.raise_for_status()
            reply = response.json()["reply"].strip()
            print("EM:", reply)
            if reply:
                remote(client, PLAY, synthesize(reply, lang))


if __name__ == "__main__":
    main()
