"""The web API: pausing across requests, the access code, and safe errors."""

import json
import os
import uuid

import pytest
from fastapi.testclient import TestClient
from test_graph import CLEAR, UNCLEAR, FakeLLM, serving

from market_scout import web
from market_scout.jobs_api import JobsAuthError


@pytest.fixture
def api(monkeypatch):
    """The real app and graph, with a fake model and jobs server. Each request builds a new
    graph, so a resumed run can only come from the checkpointer."""
    for name in ("SCOUT_ACCESS_CODE", "DATABASE_URL"):
        monkeypatch.delenv(name, raising=False)
    if url := os.getenv("TEST_DATABASE_URL"):  # run the same tests against real Postgres
        monkeypatch.setenv("DATABASE_URL", url)
    llm = FakeLLM([UNCLEAR, CLEAR])
    monkeypatch.setattr(web, "ON_VERCEL", False)
    monkeypatch.setattr(web, "load_settings", lambda: None)
    monkeypatch.setattr(web, "LLM", lambda settings: llm)
    monkeypatch.setattr(web, "make_client", lambda settings, cache_dir: serving(50))
    return TestClient(web.app)


def post(api, path, body, **kwargs):
    response = api.post(path, json=body, **kwargs)
    assert response.status_code == 200, response.text
    return [json.loads(line) for line in response.text.splitlines()]


START = {"role": "Engineer", "location": "Texas"}


def test_run_pauses_then_resumes_in_a_second_request(api):
    first = post(api, "/api/runs", START)
    assert first[-1] == {"type": "questions", "questions": UNCLEAR.questions}
    path = f"/api/runs/{first[0]['thread_id']}/answers"

    second = post(api, path, {"answers": ["Data", "Bangalore"]})
    assert second[-1]["type"] == "brief"
    asked = second[-1]["brief"]["run_notes"]["clarifications"]
    assert [c["answer"] for c in asked] == ["Data", "Bangalore"]
    assert "# Talent market brief" in second[-1]["markdown"]

    again = post(api, path, {"answers": ["Data"]})  # a double click must not run it twice
    assert again[-1]["type"] == "error" and "not waiting" in again[-1]["message"]


def test_unknown_run_is_an_error_not_a_crash(api):
    events = post(api, f"/api/runs/{uuid.uuid4()}/answers", {"answers": ["x"]})
    assert events[-1]["type"] == "error"


def test_access_code(api, monkeypatch):
    monkeypatch.setenv("SCOUT_ACCESS_CODE", "let me in")
    assert api.post("/api/runs", json=START).status_code == 401
    wrong = api.post("/api/runs", json=START, headers={"X-Access-Code": "nope"})
    assert wrong.status_code == 401
    assert post(api, "/api/runs", START, headers={"X-Access-Code": "let%20me%20in"})


def test_public_deployment_refuses_to_run_without_a_code(api, monkeypatch):
    monkeypatch.setattr(web, "ON_VERCEL", True)
    assert api.post("/api/runs", json=START).status_code == 503


def test_unexpected_errors_are_not_shown(api, monkeypatch):
    def broken(*args):
        raise RuntimeError("secret detail")

    monkeypatch.setattr(web, "make_client", broken)
    assert "secret" not in str(post(api, "/api/runs", START))


def test_known_errors_are_explained(api, monkeypatch):
    def refused(*args):
        raise JobsAuthError("The key was refused.")

    monkeypatch.setattr(web, "make_client", refused)
    assert post(api, "/api/runs", START)[-1]["message"] == "The key was refused."


@pytest.mark.parametrize("body", [{"role": ""}, {"role": "x" * 101}, {}])
def test_bad_input_is_rejected(api, body):
    assert api.post("/api/runs", json=body).status_code == 422


def test_page_loads_with_security_headers(api):
    page = api.get("/")
    assert page.status_code == 200 and "Talent Market Scout" in page.text
    assert "default-src 'none'" in page.headers["content-security-policy"]


def test_access_code_box_shows_only_when_needed(api, monkeypatch):
    assert "data-access-code hidden" in api.get("/").text
    monkeypatch.setenv("SCOUT_ACCESS_CODE", "x")
    assert "data-access-code hidden" not in api.get("/").text


def test_vercel_entry_point_exposes_the_app():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parent.parent / "app.py"
    spec = importlib.util.spec_from_file_location("vercel_entry", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.app is web.app
