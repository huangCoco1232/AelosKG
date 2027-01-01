
from __future__ import annotations
from pydantic import BaseModel, Field, field_validator, ConfigDict
from typing import Optional, Literal, List, Dict
from datetime import datetime

Season = Literal["spring","summer","autumn","winter"]

class Topic(BaseModel):
    name: str
    place_qid: Optional[str] = None
    season: Optional[Season] = None

class Qualifiers(BaseModel):
    level: int = Field(ge=1, le=5)
    trend: Optional[int] = Field(default=0)  # -1,0,1
    duration: Optional[str] = None
    confidence: float = Field(ge=0, le=1)
    notes: Optional[str] = Field(default=None, max_length=280)

    @field_validator("trend")
    @classmethod
    def trend_enum(cls, v):
        if v not in (-1,0,1):
            raise ValueError("trend must be -1, 0, or 1")
        return v

class Provenance(BaseModel):
    turn_id: str
    timestamp: datetime
    model_version: str
    prompt_id: str
    lang: str

class EpisodeCandidate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    episode_id: str
    person_id: str
    topic: Topic
    qualifiers: Qualifiers
    valid_from: datetime
    valid_to: datetime
    provenance: Provenance

class Turn(BaseModel):
    turn_id: str
    person_id: str
    timestamp: datetime
    text: str
    session_id: str
    lang: str = "en"
