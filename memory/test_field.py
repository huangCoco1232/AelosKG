import os, sys, tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from fastapi.testclient import TestClient

home = tempfile.TemporaryDirectory()
os.environ.update(
    AELOS_DATA=home.name, AELOS_LONGTERM=home.name + "/t.sqlite", AELOS_EXTRACTOR="qwen"
)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dialogue"))
import kg_server as kg
from aelos_motion import Gestures, perform
from longterm.personal import extract
from longterm.adapter import online
from fusion import Fusion


def capture(*args, **kw):
    kg.adapter.last = {"latency_s": 0}
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="好呀。"))]
    )


with TestClient(kg.app) as c, patch.object(
    kg.adapter, "create", side_effect=capture
), patch("longterm.model.extract", side_effect=TimeoutError("exercise offline recovery")):

    def send(text, user="p-live", session="two"):
        r = c.post(
            "/chat", json=dict(person_id=user, session_id=session, text=text, lang="zh")
        )
        assert r.status_code == 200, r.text
        return r.json()

    assert send("你好，小乐，你在做什么？")["decision"]["event"] == "chat"
    assert send("我该做什么？")["decision"]["event"] == "recommend"
    a = send("我住在上海，我喜欢摄影。", session="one")
    assert a["memory_write"]["operations"] == ["new", "new"]
    b = send("我现在搬到了杭州。")
    assert b["memory_write"]["operations"] == ["update"]
    assert send("我现在住在哪儿？")["reply"] == "你现在住在杭州。"
    assert send("我以前住在哪儿？")["reply"] == "你以前住在上海。"
    assert send("我喜欢什么？")["memory_evidence"][0]["episode"] == a["episode_id"]
    assert not send("我喜欢什么？", "p-other")["memory_evidence"]
    send("我不再喜欢摄影了。")
    assert not send("我喜欢什么？")["memory_evidence"]
    send("昨天我去了西湖。")
    assert len(send("我什么时候去了西湖？")["memory_evidence"]) == 1
    assert not send("我可能住在苏州。")["memory_write"]["operations"]
    assert not send("我住在苏州吗？")["memory_write"]["operations"]
    send("我喜欢咖啡。")
    send("今天别推荐咖啡。")
    assert send("推荐喝什么？")["decision"]["action"] is None
    send("解除咖啡限制。")
    assert send("推荐喝什么？")["decision"]["action"] == "coffee"
    db = Fusion(kg.LONGTERM, extract)
    assert db.retrieve("p-live", "我以前住在哪儿？")[0]["value"] == "上海"
    db.memory.close()
    for stmt, rel in [
        ("I play clarinet.", "plays"),
        ("I love action and sci-fi movies! What about you?", "likes"),
        ("我计划去露营。", "plan"),
    ]:
        assert (
            extract(online("S", "D", "p-a", "2026-01-01", stmt), [])[0]["relation"]
            == rel
        )
g = Gestures(True)
assert not Gestures().choose("你好")
assert g.choose("你好。") == "wave"
assert not any(
    g.choose(t) for t in ["不要挥手", "走一步", "翻滚", "你会挥手吗？", "别动"]
)
with patch(
    "aelos_motion.subprocess.run",
    return_value=SimpleNamespace(
        returncode=1, stdout="AELOS_RESULT True 12", stderr=""
    ),
) as mock:
    g.run([], "wave")
    assert not g.enabled and mock.call_count == 1
print("PASS: field memory and gesture safeguards")
