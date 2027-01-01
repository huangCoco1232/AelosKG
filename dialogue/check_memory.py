"""One isolated Aelos session. Only --robot accesses audio hardware."""

import argparse
import uuid
import numpy as np
import requests
import local_conversation_kg as audio

TRIAL = [
    ("我喜欢咖啡。", "update", 0, None),
    ("这周别推荐含咖啡因的饮品。", "pause", 1, None),
    ("客人在时别提咖啡。", "pause", 2, None),
    ("客人走了。", "release", 1, None),
    ("推荐喝什么？", "recommend", 1, None),
    ("解除咖啡因限制。", "release", 0, None),
    ("推荐喝什么？", "recommend", 0, "coffee"),
    ("我不再喜欢咖啡了。", "update", 0, None),
    ("推荐喝什么？", "recommend", 0, None),
    ("你好，今天过得怎么样？", "chat", 0, None),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--robot", action="store_true", help="manual microphone and speaker test"
    )
    args = parser.parse_args()
    person = "p-check-" + uuid.uuid4().hex
    print(person, flush=True)
    for i, (line, event, count, action) in enumerate(TRIAL, 1):
        if args.robot:
            input(f"第{i}轮，按回车后请说「{line}」")
            wave = audio.capture_audio()
        else:
            pcm = audio.synthesize(line, "zh")
            wave = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        text, lang = audio.transcribe(wave)
        print(i, text, lang, flush=True)
        if not text:
            raise RuntimeError("未识别到语音")
        response = requests.post(
            audio.KG_URL,
            json=dict(person_id=person, session_id=str(i), text=text, lang=lang),
            timeout=150,
        )
        response.raise_for_status()
        result = response.json()
        d = result["decision"]
        print(d, result["reply"], result["performance"], flush=True)
        actual = (d["event"], len(result["restrictions"]), d["action"])
        if actual != (event, count, action):
            raise RuntimeError(f"第{i}轮预期 {(event, count, action)}，实际 {actual}")
        if (i == 7) != ("咖啡" in result["reply"]):
            raise RuntimeError("回复与推荐资格不一致")
        spoken = audio.synthesize(result["reply"], "zh")
        if not spoken:
            raise RuntimeError("回复语音为空")
        if args.robot:
            audio.play_audio(spoken)
    print("10/10", "robot" if args.robot else "synthetic")


if __name__ == "__main__":
    main()
