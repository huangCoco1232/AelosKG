"""Play test lines at Aelos and check audio returned by its microphone or sink monitor."""

import sys
import shlex
import subprocess
import uuid
import numpy as np
import requests

from check_memory import audio, TRIAL


def main():
    if (
        len(sys.argv) != 3
        or sys.argv[1] not in ("mic", "monitor")
        or not 1 <= int(sys.argv[2]) <= len(TRIAL)
    ):
        raise SystemExit("Usage: acoustic.py mic|monitor 1..10")
    mode = sys.argv[1]
    person = "p-acoustic-" + uuid.uuid4().hex
    print(mode, person, flush=True)
    for i, (line, event, count, action) in enumerate(TRIAL[: int(sys.argv[2])], 1):
        pcm = audio.synthesize(line, "zh")
        audio.RECORD_SECONDS = int(len(pcm) / 32000) + 3
        remote = """
import subprocess as sp,sys,time
pcm=sys.stdin.buffer.read()
sink=sp.check_output(["pactl","get-default-sink"],text=True).strip()
source="bluez_input.48_01_7E_D8_2D_DB.0" if sys.argv[1]=="mic" else sink+".monitor"
opts=["--raw","--format=s16le","--rate=16000","--channels=1","--latency-msec=50"]
rec=sp.Popen(["timeout","-k","2",sys.argv[2],"parec","--device="+source]+opts,stdout=sp.PIPE)
from threading import Thread
data=[]
t=Thread(target=lambda:data.append(rec.communicate()[0]))
t.start()
time.sleep(.8)
sp.run(["paplay","--device="+sink]+opts,input=pcm,check=True,timeout=12)
t.join()
sys.stdout.buffer.write(data[0])
"""
        cmd = (
            "python3 -c "
            + shlex.quote(remote)
            + " "
            + mode
            + " "
            + str(audio.RECORD_SECONDS)
        )
        result = subprocess.run(
            audio.SSH + [cmd], input=pcm, stdout=subprocess.PIPE, timeout=75, check=True
        )
        wave = np.frombuffer(result.stdout, dtype="<i2").astype(np.float32) / 32768
        peak = np.max(np.abs(wave))
        print(i, "peak", round(float(peak), 4), flush=True)
        if peak < 0.0005:
            raise RuntimeError("no signal")
        heard, lang = audio.transcribe(wave)
        print(
            i,
            line,
            (
                heard
                if any(k in heard for k in ("咖啡", "客人", "推荐", "喝什么", "你好"))
                else "[unmatched]"
            ),
            flush=True,
        )
        if not any(k in heard for k in ("咖啡", "客人", "推荐", "喝什么", "你好")):
            raise RuntimeError("unmatched audio")
        res = requests.post(
            audio.KG_URL,
            json=dict(person_id=person, session_id=str(i), text=heard, lang=lang),
            timeout=150,
        )
        res.raise_for_status()
        data = res.json()
        d = data["decision"]
        print(d, data["reply"], flush=True)
        assert (d["event"], len(data["restrictions"]), d["action"]) == (
            event,
            count,
            action,
        )
        assert (i == 7) == ("咖啡" in data["reply"])
        audio.play_audio(audio.synthesize(data["reply"], "zh"))
        print("PASS", i, flush=True)


if __name__ == "__main__":
    main()
