import unittest, tempfile
from pathlib import Path
from unittest.mock import patch
from . import Memory, answer
from .adapter import online
from .extract import rules


def fixture(m):
    for day, who, text in [
        (1, "Alice", "我喜欢咖啡。昨天我和 Ben 去了鹿特丹。"),
        (8, "Ben", "我喜欢茶。"),
        (15, "Alice", "我现在不再喜欢咖啡了。"),
    ]:
        k = "S" + str(1 + (day - 1) // 7)
        assert (
            m.ingest_turn(
                "example", online(k, k, who, f"2026-12-{day:02d}T12:00:00", text)
            )["state"]
            == "accepted"
        )


def verify(m):
    results = []
    for q, expected, ids in [
        ("Alice 和谁去了鹿特丹？", "Ben", ["S1"]),
        ("Alice 和 Ben 什么时候去了鹿特丹？", "2026-11-30", ["S1"]),
        ("谁明确说过喜欢茶？", "Ben", ["S2"]),
        ("Alice 以前喜欢咖啡吗？", "喜欢", ["S1"]),
        ("Alice 现在还喜欢咖啡吗？", "不喜欢", ["S3"]),
        ("Alice 现在喜欢茶吗？", "无法确定", []),
    ]:
        bundle = m.retrieve("example", q, fallback=False)
        out = answer(q, bundle)
        assert (out["answer"], out["citations"]) == (expected, ids), (q, out)
        results.append(dict(question=q, **out))
    return results


class Test(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "db"
        self.m = Memory(self.path)
        self.addCleanup(self.m.close)

    def turn(self, i, text, person="Alice", scope="s", session="S"):
        return self.m.ingest_turn(
            scope, online(session, str(i), person, "2026-09-10T12:00:00", text)
        )

    def test_examples(self):
        fixture(self.m)
        self.m.close()
        frozen = Memory(self.path, readonly=True)
        self.assertFalse(frozen.windows)
        verify(frozen)
        self.assertRaises(PermissionError, frozen.ingest_turn, "s", {})
        frozen.close()

    def test_duplicate(self):
        self.turn(1, "我喜欢茶")
        self.assertEqual(self.turn(1, "我喜欢茶")["state"], "skipped")
        self.assertRaises(ValueError, self.turn, 1, "我喜欢咖啡")
        self.turn(2, "I like tea.")
        self.turn(3, "I like coffee.")
        self.assertEqual(len(self.m.rows("s", "facts")), 2)
        self.assertEqual(len(self.m.rows("s", "evidence")), 3)

    def test_relay(self):
        self.turn(1, "我不喜欢茶")
        self.turn(2, "Alice 喜欢茶", "Ben")
        self.assertEqual(
            [x["status"] for x in self.m.rows("s", "facts")], ["current", "pending"]
        )
        self.assertEqual(
            answer("Alice 喜欢茶吗？", self.m.retrieve("s", "Alice 喜欢茶吗？"))[
                "answer"
            ],
            "不喜欢",
        )

    def test_window(self):
        self.turn(1, "我喜欢咖啡")
        self.turn(2, "我也喜欢它", "Ben")
        self.assertEqual(len(self.m.rows("s", "facts")), 2)
        for i in range(3, 14):
            self.turn(i, "Hi")
        self.assertEqual(len(self.m.windows["s"][1]), 10)
        self.turn(14, "我也喜欢它", "Sam", session="S2")
        self.assertEqual(len(self.m.windows["s"][1]), 1)
        self.assertEqual(len(self.m.rows("s", "facts")), 2)

    def test_time(self):
        self.turn(1, "上个月我喝了咖啡。")
        self.assertEqual(self.m.rows("s", "episodes")[0]["event_time"], "2026-08")
        self.assertFalse(self.m.rows("s", "facts"))

    def test_isolation(self):
        self.turn(1, "我喜欢茶")
        self.turn(1, "我喜欢咖啡", scope="s2")
        self.assertFalse(self.m.retrieve("s2", "Alice 喜欢茶吗？")["evidence"])

    def test_retry(self):
        def bad(t, h):
            a = rules(t, h)
            return a + [dict(a[0], source="wrong")]

        self.m.extractor = bad
        self.assertEqual(self.turn(1, "我喜欢茶")["state"], "failed")
        self.assertFalse(self.m.rows("s", "facts"))
        self.assertFalse(self.m.rows("s", "evidence"))
        self.m.extractor = rules
        self.assertEqual(
            self.m.ingest_turn(
                "s",
                online("S", "1", "Alice", "2026-09-10T12:00:00", "我喜欢茶"),
                retry=True,
            )["state"],
            "accepted",
        )

    def test_citation(self):
        self.turn(1, "我喜欢茶")
        with patch(
            "longterm.model.generate",
            return_value=dict(answer="invented", citations=["x"]),
        ):
            self.assertFalse(
                answer(
                    "Alice 喜欢茶吗？", self.m.retrieve("s", "Alice 喜欢茶吗？"), "qwen"
                )["citations"]
            )

    def test_alias(self):
        self.turn(1, "我喜欢茶")
        self.m.confirm_alias("s", "Alice", "Al")
        self.turn(2, "我喜欢咖啡", "Al")
        self.assertEqual(len(self.m.rows("s", "entities", "type='person'")), 1)
        self.assertEqual(
            answer("Al 喜欢茶吗？", self.m.retrieve("s", "Al 喜欢茶吗？"))["answer"],
            "喜欢",
        )

    def test_guard(self):
        self.turn(1, "I painted a sunrise last year.")
        q = "When did Alice paint a sunrise?"
        with patch(
            "longterm.model.generate",
            return_value=dict(answer="2025-09-10", citations=["1"]),
        ):
            self.assertEqual(
                answer(q, self.m.retrieve("s", q), "qwen")["answer"], "2025"
            )

    def test_unknown_person(self):
        self.turn(1, "我喜欢茶")
        self.assertFalse(self.m.retrieve("s", "Ben 喜欢茶吗？")["evidence"])

    def test_api(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from .api import attach

        app = FastAPI()
        memory = attach(app, self.path)
        with TestClient(app) as client:
            payload = dict(
                scope_id="example",
                **online("a", "d", "Alice", "2026-01-03T11:11:12", "我喜欢茶"),
            )
            self.assertEqual(
                client.post("/memory/ingest", json=payload).json()["state"], "accepted"
            )
            self.assertEqual(
                client.post(
                    "/memory/ingest", json=dict(payload, text="我喜欢咖啡")
                ).status_code,
                422,
            )
            client.post("/memory/end", json=dict(scope_id="example"))
            self.assertFalse(memory.windows)
            query = dict(
                scope_id="example", question="Alice 喜欢茶吗？", backend="extractive"
            )
            self.assertEqual(
                client.post("/memory/answer", json=query).json()["citations"], ["d"]
            )
            self.assertEqual(
                client.post(
                    "/memory/retrieve", json=dict(query, scope_id="another")
                ).json()["evidence"],
                [],
            )
        memory.close()
