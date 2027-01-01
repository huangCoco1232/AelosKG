"""Local text routes on the existing Aelos FastAPI application."""

from collections import defaultdict
from threading import Lock
from typing import Literal
from fastapi import HTTPException
from pydantic import BaseModel, Field
from . import Memory, answer
from .adapter import online


class Scope(BaseModel):
    scope_id: str = Field(min_length=1, max_length=128)


class Input(Scope):
    session_id: str
    dia_id: str
    speaker_id: str
    recorded_at: str
    text: str
    retry: bool = False


class Query(Scope):
    question: str = Field(min_length=1, max_length=4000)
    fallback: bool = True
    backend: Literal["extractive", "qwen"] = "qwen"


def attach(app, path, extractor="qwen", *, shared_memory=None, shared_lock=None):
    lock = shared_lock or Lock()
    scopes = defaultdict(Lock)
    memory = shared_memory or Memory(path, extractor=extractor, shared=True)

    @app.post("/memory/ingest")
    def ingest(req: Input):
        with scopes[req.scope_id]:
            try:
                return memory.ingest_turn(
                    req.scope_id,
                    online(
                        req.session_id,
                        req.dia_id,
                        req.speaker_id,
                        req.recorded_at,
                        req.text,
                    ),
                    retry=req.retry,
                    lock=lock,
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc

    @app.post("/memory/retrieve")
    def retrieve(req: Query):
        with lock:
            return memory.retrieve(req.scope_id, req.question, fallback=req.fallback)

    @app.post("/memory/answer")
    def respond(req: Query):
        bundle = retrieve(req)
        try:
            return dict(**bundle, **answer(req.question, bundle, req.backend))
        except Exception as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.post("/memory/end")
    def end(req: Scope):
        with scopes[req.scope_id], lock:
            memory.end_session(req.scope_id)
        return {"ended": True}

    return memory


if __name__ == "__main__":
    import uvicorn

    import kg_server

    uvicorn.run(kg_server.app, host="127.0.0.1", port=8765, workers=1)
