"""Forecast every question that needs it, then stop. A timer runs this every 20 minutes.

Logs are public on GitHub, so they show question numbers and usage, never a forecast.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import agent
import metaculus

TOURNAMENTS = os.environ.get("TOURNAMENTS") or "minibench,spring-futureeval-2027,market-pulse-27q1"
# One run per entry, as model:effort. Two different models make different mistakes, so they average well.
AGENTS = os.environ.get("AGENTS") or "claude-opus-5-6:xhigh,claude-fable-5-2:high"
AT_ONCE = int(os.environ.get("AT_ONCE") or 3)


class CommentMissing(RuntimeError):
    """The forecast is in but its comment is not. The rules need both, so a person must look."""


def forecast(question: dict) -> tuple[object, str, list[dict]]:
    """Independent runs, averaged. One good run is enough to post."""
    forecasts, notes, usages, errors = [], [], [], []
    settings = [entry.strip().split(":") for entry in AGENTS.split(",")]
    with ThreadPoolExecutor(len(settings)) as pool:
        jobs = [pool.submit(agent.ask, question, model, effort) for model, effort in settings]
        for job in jobs:
            try:
                value, answer, usage = job.result()
            except Exception as error:
                errors.append(str(error))
                continue
            forecasts.append(value)
            usages.append(usage)
            links = "\n".join(f"- {url}" for url in answer["sources"][:12])
            notes.append(f"{answer['reasoning']}\n\nSources:\n{links or '- none'}")
    if not forecasts:
        raise RuntimeError(errors[0])
    comment = "\n\n---\n\n".join(f"**Run {i} of {len(notes)}**\n\n{note}" for i, note in enumerate(notes, 1))
    return agent.pool(forecasts, question), comment, usages


def handle(question: dict) -> str:
    question = metaculus.details(question)
    if question.get("status") != "open" or not metaculus.needs_forecast(question):
        return f"{name(question)}: nothing to do"
    value, comment, usages = forecast(question)
    if question.get("label"):  # the comments of a whole group share one page
        comment = f"**{question['label']}**\n\n{comment}"
    metaculus.post_forecast(question, value)
    try:
        metaculus.post_comment(question, comment)
    except Exception as error:
        raise CommentMissing(f"forecast posted, comment failed: {error}") from error
    price = sum(u["api_price_usd"] for u in usages)
    longest = max(u["seconds"] for u in usages)
    return f"{name(question)}: posted from {len(usages)} run(s), {longest}s, would cost ${price:.2f} at API prices"


def closes_soon(question: dict) -> bool:
    """True when the next timer run may be too late."""
    end = metaculus.deadline(question)
    return end is not None and end - datetime.now(timezone.utc) < timedelta(hours=1)


def name(question: dict) -> str:
    return f"{question['post_id']}/{question['id']}"


def main() -> int:
    """Exit code 1 makes GitHub email the owner, so use it only when a person is needed."""
    if not os.environ.get("METACULUS_TOKEN"):
        print("METACULUS_TOKEN is not set.")
        return 1
    questions, alarm = {}, False
    for tournament in TOURNAMENTS.split(","):
        try:
            for question in metaculus.open_questions(tournament.strip()):
                questions.setdefault(question["id"], question)
        except Exception as error:
            alarm = True
            print(f"Could not list {tournament}: {error}")
    print(f"{len(questions)} question(s) to forecast")
    with ThreadPoolExecutor(AT_ONCE) as pool:
        jobs = {pool.submit(handle, q): q for q in questions.values()}
        for job, question in jobs.items():
            try:
                print(job.result())
            except Exception as error:
                alarm = alarm or isinstance(error, CommentMissing) or closes_soon(question)
                print(f"{name(question)}: failed. {error}")
    return 1 if alarm else 0


if __name__ == "__main__":
    sys.exit(main())
