from __future__ import annotations
from typing import Dict, Optional
import json, os, difflib, unicodedata, time
from pathlib import Path

def _norm(s: str) -> str:
    if not s: return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s.casefold().strip()

class PlaceResolver:
    def __init__(self, mapping: Dict[str,str], *, auto_persist: bool=False, store_path: Optional[str]=None, pending_path: Optional[str]=None, fuzzy_cutoff: float=0.86):
        self.mapping = {_norm(k): v for k, v in mapping.items()}
        self.auto_persist = auto_persist
        self.store_path = store_path
        self.pending_path = pending_path
        self.fuzzy_cutoff = fuzzy_cutoff

    @classmethod
    def from_file(cls, path: str, **kwargs) -> "PlaceResolver":
        with open(path, 'r', encoding='utf-8') as f:
            mapping = json.load(f)
        return cls(mapping, store_path=path, **kwargs)

    def _save(self):
        if not self.store_path:
            return
        tmp = self.store_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.mapping, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.store_path)

    def _log_pending(self, mention: str, text: str, suggestion: Optional[str]=None, score: Optional[float]=None):
        if not self.pending_path:
            return
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mention": mention, "suggestion_key": suggestion, "score": score, "text": text}
        Path(self.pending_path).parent.mkdir(parents=True, exist_ok=True)
        with open(self.pending_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def resolve(self, text: str) -> Optional[str]:
        if not text:
            return None
        text_l = _norm(text)

        # längster Substring
        subs = [(k, q) for k, q in self.mapping.items() if k and k in text_l]
        if subs:
            k, q = max(subs, key=lambda kv: len(kv[0]))
            return q

        # fuzzy
        keys = list(self.mapping.keys())
        cand = difflib.get_close_matches(text_l, keys, n=1, cutoff=self.fuzzy_cutoff)
        if cand:
            k = cand[0]
            qid = self.mapping[k]
            if self.auto_persist and self.store_path:
                self.mapping[text_l] = qid
                self._save()
            else:
                self._log_pending(mention=text, text=text, suggestion=k, score=None)
            return qid

        self._log_pending(mention=text, text=text)
        return None