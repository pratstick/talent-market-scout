"""Web page and API. Each request may reach a different server, so a paused run is kept in
Postgres (DATABASE_URL) and found again by its thread id. Without one, it is kept in memory."""

import json
import logging
import os
import secrets
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Iterator, Optional
from urllib.parse import unquote

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import Connection
from psycopg.rows import dict_row
from pydantic import BaseModel, Field, StringConstraints

from .brief import to_markdown
from .config import ConfigError, load_settings
from .graph import build_graph, make_serde
from .jobs_api import JobsAPIError
from .llm import LLM, LLMError
from .models import HiringRequest
from .runner import advance, make_client, run_config

log = logging.getLogger(__name__)
PAGE = Path(__file__).parent / "static" / "index.html"
ON_VERCEL = bool(os.getenv("VERCEL"))
# Vercel's disk is read-only apart from /tmp.
CACHE_DIR = Path("/tmp/jobs-cache") if ON_VERCEL else Path(".cache/jobs")

HEADERS = {
    # Job ads are written by strangers: no outside scripts, and no framing by other sites.
    "Content-Security-Policy": "default-src 'none'; script-src 'self' 'unsafe-inline'; "
    "style-src 'unsafe-inline'; connect-src 'self'; img-src data:; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}

app = FastAPI(title="Talent Market Scout", docs_url=None, redoc_url=None, openapi_url=None)
_memory = MemorySaver(serde=make_serde())
_tables_ready = False

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, max_length=100)]
Answer = Annotated[str, StringConstraints(strip_whitespace=True, max_length=300)]


class StartRun(BaseModel):
    role: Annotated[ShortText, Field(min_length=2)]
    location: ShortText = ""
    seniority: Optional[ShortText] = None


class Answers(BaseModel):
    answers: list[Answer] = Field(min_length=1, max_length=3)


@contextmanager
def checkpointer():
    global _tables_ready
    url = os.getenv("DATABASE_URL")
    if not url:
        if ON_VERCEL:
            raise ConfigError("DATABASE_URL is not set, so paused runs cannot be saved.")
        yield _memory
        return
    # prepare_threshold=None: hosted Postgres poolers do not support prepared statements.
    with Connection.connect(
        url, autocommit=True, prepare_threshold=None, row_factory=dict_row
    ) as conn:
        saver = PostgresSaver(conn, serde=make_serde())
        if not _tables_ready:
            saver.setup()
            _tables_ready = True
        yield saver


def check_code(given: Optional[str]) -> None:
    """Every run spends paid quota, so a public deployment must have an access code."""
    expected = os.getenv("SCOUT_ACCESS_CODE")
    if not expected:
        if ON_VERCEL:
            raise HTTPException(503, "SCOUT_ACCESS_CODE is not set on the server.")
        return
    # The page percent-encodes the code, because headers cannot carry every character.
    if not secrets.compare_digest(unquote(given or "").encode(), expected.encode()):
        raise HTTPException(401, "That access code is not right.")


def events(thread_id: str, step: HiringRequest | list[str]) -> Iterator[str]:
    """One JSON object per line, sent as each step finishes."""

    def line(kind: str, **data) -> str:
        return json.dumps({"type": kind, **data}) + "\n"

    yield line("started", thread_id=thread_id)
    try:
        settings = load_settings()
        with checkpointer() as saver:
            graph = build_graph(LLM(settings), make_client(settings, CACHE_DIR), saver)
            if isinstance(step, list):
                if graph.get_state(run_config(thread_id)).next != ("ask_user",):
                    yield line("error", message="This run is not waiting for answers. Start a new one.")
                    return
            for kind, value in advance(graph, thread_id, step):
                if kind == "progress":
                    yield line("progress", message=value)
                elif kind == "questions":
                    yield line("questions", questions=value)
                elif kind == "stopped":
                    yield line("error", message=value)
                else:
                    yield line("brief", brief=value.model_dump(), markdown=to_markdown(value))
    except (ConfigError, JobsAPIError) as exc:  # written to be safe to show
        yield line("error", message=str(exc))
    except LLMError:
        log.exception("Model failure")
        yield line("error", message="The AI model is not responding. Please try again in a minute.")
    except Exception:
        log.exception("Run failed")  # details stay in the server log
        yield line("error", message="Something went wrong. Please start a new run.")


def stream(thread_id: str, step: HiringRequest | list[str]) -> StreamingResponse:
    return StreamingResponse(
        events(thread_id, step), media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@app.get("/", response_class=HTMLResponse)
def page() -> HTMLResponse:
    html = PAGE.read_text(encoding="utf-8")
    if not ON_VERCEL and not os.getenv("SCOUT_ACCESS_CODE"):
        html = html.replace("<label data-access-code>", "<label data-access-code hidden>")
    return HTMLResponse(html, headers=HEADERS)


@app.post("/api/runs")
def start(body: StartRun, x_access_code: Annotated[Optional[str], Header()] = None):
    check_code(x_access_code)
    request = HiringRequest(
        role=body.role, location=body.location, seniority=body.seniority or None
    )
    return stream(str(uuid.uuid4()), request)


@app.post("/api/runs/{thread_id}/answers")
def answer(
    thread_id: uuid.UUID, body: Answers, x_access_code: Annotated[Optional[str], Header()] = None
):
    check_code(x_access_code)
    return stream(str(thread_id), body.answers)


def main() -> None:
    """Run locally: scout-web"""
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
