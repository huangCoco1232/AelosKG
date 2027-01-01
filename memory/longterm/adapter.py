import re
from datetime import datetime


def sessions(conversation):
    for n in sorted(
        int(k[8:]) for k in conversation if re.fullmatch(r"session_\d+", k)
    ):
        key = f"session_{n}"
        ts = datetime.strptime(
            conversation[key + "_date_time"], "%I:%M %p on %d %B, %Y"
        ).isoformat()
        yield [
            dict(
                session_id=key,
                recorded_at=ts,
                speaker_id=t["speaker"],
                text=t["text"],
                dia_id=t["dia_id"],
            )
            for t in conversation[key]
        ]


def online(session_id, turn_id, speaker_id, timestamp, text):
    return dict(
        session_id=session_id,
        dia_id=turn_id,
        speaker_id=speaker_id,
        recorded_at=timestamp,
        text=text,
    )
