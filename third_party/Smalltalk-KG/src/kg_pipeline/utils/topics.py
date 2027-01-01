from __future__ import annotations
from typing import Dict
import json
import re

from .topic_rules import infer_topic_from_keywords


class TopicMapper:
    def __init__(self, mapping: Dict[str, str]):
        """
        Simple keyword-based TopicMapper with an additional
        heuristic layer (infer_topic_from_keywords).

        - mapping: Dict[keyword -> canonical_topic]
        """
        # mapping of keyword -> canonical topic
        self.mapping = {k.lower(): v for k, v in mapping.items()}
        # Supplement existing topic files, including those copied on older installs.
        for topic, words in {
            "weather": "天气 下雨 晴天 下雪",
            "family": "家人 爸爸 妈妈 女儿 儿子 孩子",
            "activity": "散步 锻炼 跑步 健身",
            "hobby": "爱好 绘画 画画 音乐 阅读 下棋",
            "food-drink": "咖啡 喝茶 早餐 午餐 晚餐",
            "pet": "宠物 小狗 小猫 养猫 养狗",
        }.items():
            if topic in self.mapping.values():
                for word in words.split():
                    self.mapping.setdefault(word, topic)
        self.allowed = sorted(set(self.mapping.values()))

    @classmethod
    def from_file(cls, path: str) -> "TopicMapper":
        with open(path, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        return cls(mapping)

    def _has_token(self, text_lower: str, token: str) -> bool:
        """
        Word-aware keyword lookup:
        - multi-word tokens: simple substring
        - single-word tokens: word-boundary match
        This avoids e.g. 'cat' matching 'cathedral'.
        """
        if " " in token or re.search("[一-鿿]", token):
            return token in text_lower
        pattern = rf"\b{re.escape(token)}\b"
        return re.search(pattern, text_lower) is not None

    def map_topic(self, text: str) -> str:
        """
        1. Use the classic keyword-mapping logic with word-aware matching.
        2. Pass the result through infer_topic_from_keywords, which is
           tuned to your geronto domain and UTTERANCES-style prompts.
        """
        if not text:
            base_topic = "other"
        else:
            t = text.lower()
            base_topic = "other"

            # keyword lookup (safer matching)
            for k, v in self.mapping.items():
                if self._has_token(t, k):
                    base_topic = v
                    break

        # heuristic refinement / correction
        final_topic = infer_topic_from_keywords(text, base_topic)
        return final_topic
