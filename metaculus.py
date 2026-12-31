"""The few Metaculus API calls the bot needs."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://www.metaculus.com/api"
TYPES = ("binary", "multiple_choice", "numeric", "discrete")


def _call(method: str, path: str, body=None, tries: int = 4):
    request = urllib.request.Request(
        API + path,
        method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Token {os.environ['METACULUS_TOKEN']}", "Content-Type": "application/json"},
    )
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                text = reply.read().decode()
                return json.loads(text) if text else None
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")[:300]
            if error.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise RuntimeError(f"Metaculus said {error.code} to {method} {path.split('?')[0]}: {detail}") from None
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == tries - 1:
                raise RuntimeError(f"Metaculus did not answer {method} {path.split('?')[0]}: {error}") from None
        time.sleep(5 * 2**attempt)


def open_questions(tournament: str) -> list[dict]:
    """Open questions in one tournament that this bot has not forecast yet, soonest to close first."""
    found, offset = [], 0
    while True:
        query = urllib.parse.urlencode(
            {
                "tournaments": tournament,
                "statuses": "open",
                "forecast_type": ",".join(TYPES),
                "include_description": "true",
                "limit": 50,
                "offset": offset,
            }
        )
        page = _call("GET", f"/posts/?{query}")
        for post in page["results"]:
            question = post.get("question")
            if question and question.get("status") == "open" and question.get("type") in TYPES:
                found.append({**question, "post_id": post["id"]})
        offset += 50
        if not page.get("next") or not page["results"]:
            break
    waiting = [q for q in found if not already_forecast(q)]
    return sorted(waiting, key=lambda q: q.get("scheduled_close_time") or "9999")


def details(question: dict) -> dict:
    """The full, current version of a question. The list can leave fields out."""
    post = _call("GET", f"/posts/{question['post_id']}/")
    return {**post["question"], "post_id": question["post_id"]}


def already_forecast(question: dict) -> bool:
    latest = (question.get("my_forecasts") or {}).get("latest") or {}
    return latest.get("forecast_values") is not None


def post_forecast(question: dict, forecast) -> None:
    kind = question["type"]
    _call(
        "POST",
        "/questions/forecast/",
        [
            {
                "question": question["id"],
                "source": "api",
                "probability_yes": forecast if kind == "binary" else None,
                "probability_yes_per_category": forecast if kind == "multiple_choice" else None,
                "continuous_cdf": forecast if kind in ("numeric", "discrete") else None,
            }
        ],
    )


def post_comment(question: dict, text: str) -> None:
    """Private, as the tournament rules ask. Metaculus makes it public after the question closes."""
    _call(
        "POST",
        "/comments/create/",
        {"on_post": question["post_id"], "text": text, "parent": None, "included_forecast": True, "is_private": True},
    )
