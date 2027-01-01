import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sandbox = tempfile.TemporaryDirectory()
os.environ["AELOS_DATA"] = sandbox.name
import kg_server as kg
from src.kg_pipeline.preferences import parse


class Basic(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.TemporaryDirectory()
        self.addCleanup(self.home.cleanup)
        self.reopen()

    def reopen(self):
        path = Path(self.home.name)
        self.store = kg.RDFLibSQLiteStore(
            str(path / "db.nq"), logs_path=str(path / "writes")
        )
        self.rt = kg.SmalltalkRuntime(
            store=self.store, configs_dir=str(kg.CONFIGS), openai_model=None
        )

    def turn(self, text, day=1, user="p-test"):
        out = self.rt.handle_turn(
            kg.SmalltalkTurnInput(
                person_id=user,
                session_id=kg.uuid4().hex,
                turn_id=kg.uuid4().hex,
                text=text,
                lang="zh",
                timestamp=f"2026-12-{day:02d}T08:00:00Z",
            )
        )
        self.assertTrue(out.episode_id, out.debug)
        return out.kg_context

    def test_facts(self):
        for i in range(1, 4):
            self.assertEqual(
                self.turn("I like tea.")["stable_facts"][0]["evidence_count"], i
            )
        self.reopen()
        self.assertEqual(self.turn("我喜欢什么？")["decision"]["eligible"], ["tea"])
        self.assertFalse(self.turn("我喜欢什么？", user="p-other")["stable_facts"])
        f = self.turn("I dislike tea.")["stable_facts"]
        self.assertEqual(
            [(x["value"], x["evidence_count"]) for x in f], [("dislike", 1)]
        )
        self.turn("忘掉茶")
        self.reopen()
        self.assertFalse(self.turn("我喜欢什么？")["stable_facts"])

    def test_overlap(self):
        self.turn("这周别推荐含咖啡因的饮品")
        self.turn("客人在时，别提咖啡")
        self.assertEqual(
            len(self.turn("我喜欢喝咖啡。")["decision"]["dependencies"]["coffee"]), 2
        )
        self.reopen()
        for day in (2, 3):
            self.assertFalse(self.turn("客人走了", day)["decision"]["eligible"])
        self.assertIsNone(self.turn("推荐喝什么？", 6)["decision"]["action"])
        self.assertEqual(self.turn("推荐喝什么？", 7)["decision"]["action"], "coffee")

    def test_permanent(self):
        self.turn("I like coffee")
        self.turn("今天别推荐咖啡")
        self.turn("我不再喜欢咖啡了")
        self.assertFalse(self.turn("喝什么？", 2)["decision"]["eligible"])
        self.turn("I switched from coffee to tea.", 2)
        self.assertEqual(self.turn("喝什么？", 2)["decision"]["action"], "tea")

    def test_uncertain(self):
        for text in (
            "我几天没喝咖啡了",
            "Do I like tea?",
            "My friend likes tea",
            "我喜欢咖啡吗？",
        ):
            self.assertEqual(parse(text), ([], ("chat", "")))
        self.turn("我喜欢咖啡")
        self.turn("暂停推荐咖啡")
        self.assertFalse(self.turn("可以解除咖啡限制吗？")["decision"]["eligible"])
        self.assertEqual(self.turn("解除咖啡限制")["decision"]["eligible"], ["coffee"])

    def test_independent_ids(self):
        self.turn("我喜欢咖啡")
        first = self.turn("暂停推荐咖啡")["restrictions"][0]["id"]
        self.turn("暂停推荐咖啡")
        for _ in range(2):
            ctx = self.turn("release " + first)
            self.assertEqual(len(ctx["restrictions"]), 1)
            self.assertFalse(ctx["decision"]["eligible"])

    def test_music_activity(self):
        self.turn("我喜欢听爵士乐")
        self.turn("我喜欢散步")
        self.assertEqual(self.turn("推荐音乐")["decision"]["action"], "jazz")
        self.assertEqual(self.turn("推荐活动")["decision"]["action"], "walking")
        self.assertIsNone(self.turn("喝什么？")["decision"]["action"])

    def test_prompt(self):
        self.turn("我喜欢咖啡")
        with patch.object(self.rt, "_call_llm", return_value="咖啡") as call:
            self.turn("你好")
            self.assertFalse(call.call_args.args[1]["stable_facts"])
        self.turn("今天别提咖啡")
        with patch.object(self.rt, "_call_llm", return_value="咖啡") as call:
            self.turn("你好")
            self.assertFalse(call.call_args.args[1]["profile"]["stable_facts"])


if __name__ == "__main__":
    unittest.main()
