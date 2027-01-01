import sys
import json
from pathlib import Path
from datetime import datetime, timezone

REPO = (
    Path(__file__).resolve().parents[2]
    / "third_party"
    / "Smalltalk-KG"
)

sys.path.insert(0, str(REPO))

from src.kg_pipeline.models import Turn
from src.kg_pipeline.utils.topics import TopicMapper
from src.kg_pipeline.utils.resolver import PlaceResolver
from src.kg_pipeline.extractors.constrained import (
    ConstrainedLLMExtractor
)
from src.kg_pipeline.validators.shacl import SHACLValidator

mapper = TopicMapper.from_file(
    str(REPO / "configs/topics.json")
)

resolver = PlaceResolver.from_file(
    str(REPO / "configs/places.json"),
    auto_persist=False,
    pending_path=str(
        REPO.parents[1]
        / "experiments/smalltalk_kg/audit_places_pending.ndjson"
    )
)

extractor = ConstrainedLLMExtractor(
    topic_mapper=mapper,
    place_resolver=resolver,
    model_version="extractor-1.0",
    prompt_id="extract_episode_v1"
)

validator = SHACLValidator(
    str(
        REPO
        / "src/kg_pipeline/schemas/episode_candidate.schema.json"
    )
)

TESTS = [
    ("T01", "I like tea."),
    ("T02", "I don't like tea."),
    ("T03", "I hate tea."),
    ("T04", "I like coffee."),
    ("T05", "I don't like tea, but I enjoy coffee."),
    ("T06", "I used to like tea, but now I prefer coffee."),
    ("T07", "Yesterday I went for a walk."),
    ("T08", "My granddaughter Anna loves dancing."),
    ("T09", "I have no pain today."),
    ("T10", "I have severe pain today.")
]

timestamp = datetime(
    2025, 9, 1, 9, 0,
    tzinfo=timezone.utc
)

results = []

for test_id, text in TESTS:

    turn = Turn(
        person_id="p-audit",
        session_id="audit-session",
        turn_id=test_id,
        text=text,
        lang="en",
        timestamp=timestamp
    )

    candidate = extractor.extract(turn)

    valid, errors = validator.validate(candidate)

    record = {
        "test_id": test_id,
        "input": text,
        "mapped_topic": mapper.map_topic(text),
        "schema_valid": valid,
        "validation_errors": errors,
        "candidate": candidate
    }

    results.append(record)

    print("\n" + "=" * 60)
    print(test_id, text)
    print("=" * 60)

    print(json.dumps(
        record,
        indent=2,
        ensure_ascii=False,
        default=str
    ))

output = Path(__file__).with_name(
    "exp017_extractor_audit.json"
)

output.write_text(
    json.dumps(
        results,
        ensure_ascii=False,
        indent=2,
        default=str
    ),
    encoding="utf-8"
)

print("\n===== SUMMARY =====")

for row in results:

    c = row["candidate"]
    q = c["qualifiers"]

    print(
        f"{row['test_id']} | "
        f"topic={c['topic']['name']} | "
        f"level={q.get('level')} | "
        f"mood={q.get('mood')} | "
        f"pain={q.get('pain_level')} | "
        f"trend={q.get('trend')} | "
        f"confidence={q.get('confidence')} | "
        f"stable_facts={c.get('stable_facts', [])} | "
        f"schema_valid={row['schema_valid']}"
    )

print("\nSaved:", output)
