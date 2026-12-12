"""Command line: scout "Data Analyst" "Bangalore" """

import argparse
import re
import sys
import uuid
from pathlib import Path

from .brief import to_markdown
from .config import ConfigError, load_settings
from .graph import build_graph
from .jobs_api import JobsAPIError
from .llm import LLM, LLMError
from .models import HiringRequest, MarketBrief
from .runner import advance, make_client


def ask(questions: list[str]) -> list[str]:
    print("\nBefore I search, I need to check:")
    return [input(f"  {i}. {q}\n     > ") for i, q in enumerate(questions, 1)]


def run(graph, request: HiringRequest) -> MarketBrief | None:
    """Run to completion, asking in the terminal whenever the graph pauses."""
    thread_id, step = str(uuid.uuid4()), request
    while True:
        for kind, value in advance(graph, thread_id, step):
            if kind == "progress":
                print(f"- {value}", flush=True)
            elif kind == "questions":
                step = ask(value)
            elif kind == "stopped":
                print(f"Stopped: {value}", file=sys.stderr)
                return None
            else:
                return value


def save(brief: MarketBrief, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (folder / "brief.md").write_text(to_markdown(brief), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Scout the talent market for a role")
    parser.add_argument("role")
    parser.add_argument("location", nargs="?", default="")
    parser.add_argument("--seniority")
    parser.add_argument("--work-mode", choices=["remote", "hybrid", "onsite"])
    parser.add_argument("--currency", help="ISO code, e.g. INR")
    parser.add_argument("--out", type=Path, help="Folder for brief.json and brief.md")
    args = vars(parser.parse_args())
    out = args.pop("out")
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles may default to cp1252
    try:
        settings = load_settings()
        client = make_client(settings, Path(".cache/jobs"))
        try:
            brief = run(build_graph(LLM(settings), client), HiringRequest(**args))
        finally:
            print(f"Jobs API calls used: {client.calls_made} of {client.max_calls}")
        if brief is None:
            return 1
        slug = re.sub(r"[^a-z0-9]+", "-", f"{brief.role} {brief.location}".lower()).strip("-")
        out = out or Path("runs") / slug
        save(brief, out)
        print(f"\n{to_markdown(brief)}\nSaved to {out}")
    except (ConfigError, JobsAPIError, LLMError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nCancelled.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
