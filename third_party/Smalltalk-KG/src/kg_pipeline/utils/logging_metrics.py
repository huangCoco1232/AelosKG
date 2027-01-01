from __future__ import annotations
from typing import Dict, Any, List
import time, json, os
from dataclasses import dataclass, field
from statistics import quantiles

# Event/Stage Enums (RE-4)
EVENT = {
    "OFF_SCHEMA_JSON": "OFF_SCHEMA_JSON",
    "TYPE_CAST_FAIL": "TYPE_CAST_FAIL",
    "CANON_MISS": "CANON_MISS",
    "SHACL_VIOLATION": "SHACL_VIOLATION",
    "OOS_BUCKETED": "OOS_BUCKETED",
    "DEDUP_MERGED": "DEDUP_MERGED",
    "INSERT_FAIL": "INSERT_FAIL",
    "INSERT_OK": "INSERT_OK",
    "CANDIDATE_PRODUCED": "CANDIDATE_PRODUCED",
}

STAGE = {
    "EXTRACTION": "EXTRACTION",
    "NORMALIZE": "NORMALIZE",
    "VALIDATE": "VALIDATE",
    "DEDUP": "DEDUP",
    "INSERT": "INSERT",
}

def p95(samples: List[float]) -> float:
    if not samples:
        return 0.0
    try:
        return quantiles(samples, n=100)[94]  # 95th percentile
    except Exception:
        samples_sorted = sorted(samples)
        k = max(0, int(0.95 * (len(samples_sorted)-1)))
        return samples_sorted[k]

@dataclass
class Metrics:
    turns: int = 0
    candidates: int = 0
    off_schema: int = 0
    shacl_rejects: int = 0
    merges: int = 0

    extraction_ms_samples: List[float] = field(default_factory=list)
    normalize_ms_samples: List[float] = field(default_factory=list)
    validate_ms_samples: List[float] = field(default_factory=list)

    def rates(self) -> Dict[str, float]:
        return {
            "OffSchemaRate": (self.off_schema / self.turns) if self.turns else 0.0,
            "SHACLRejectRate": (self.shacl_rejects / max(1,self.candidates)),
            "Coverage": (self.candidates / max(1,self.turns)),
            "DuplicateRate": (self.merges / max(1,self.candidates)),
            "p95ExtractionMs": p95(self.extraction_ms_samples),
            "p95NormalizeMs": p95(self.normalize_ms_samples),
            "p95ValidateMs": p95(self.validate_ms_samples),
        }

class NDJSONLogger:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path

    def log(self, *, person_id: str, turn_id: str, stage: str, event: str, latency_ms: float | None = None, error_type: str | None = None, detail: Dict[str,Any] | None = None):
        rec = {
            "ts_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "person_id": person_id,
            "turn_id": turn_id,
            "stage": stage,
            "event": event,
            "error_type": error_type,
            "latency_ms": latency_ms,
            "detail": detail or {}
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")