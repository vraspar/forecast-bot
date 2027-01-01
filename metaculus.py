"""The few Metaculus API calls the bot needs."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

API = "https://www.metaculus.com/api"
TYPES = ("binary", "multiple_choice", "numeric", "discrete")
# Market Pulse questions stay open for days and only the forecast standing at the end counts, so those get one
# update. The other tournaments allow one forecast per question.
UPDATED_TOURNAMENTS = "market-pulse"
UPDATE_WINDOW = timedelta(hours=2)  # long enough for several timer runs, as GitHub can start them late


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
    """Open questions in one tournament that need a forecast now, soonest deadline first."""
    found, offset = [], 0
    update = tournament.startswith(UPDATED_TOURNAMENTS)
    while True:
        query = urllib.parse.urlencode(
            {
                "tournaments": tournament,
                "statuses": "open",
                "forecast_type": ",".join((*TYPES, "group_of_questions")),
                "include_description": "true",
                "limit": 50,
                "offset": offset,
            }
        )
        page = _call("GET", f"/posts/?{query}")
        for post in page["results"]:
            for question in _questions(post):
                if question.get("status") == "open" and question.get("type") in TYPES:
                    found.append({**question, "update_near_close": update})
        offset += 50
        if not page.get("next") or not page["results"]:
            break
    return sorted(filter(needs_forecast, found), key=lambda q: deadline(q) or datetime.max.replace(tzinfo=timezone.utc))


def _questions(post: dict) -> list[dict]:
    """A post holds one question, or a group whose subquestions share the group's rules."""
    group = post.get("group_of_questions")
    if not group:
        return [{**post["question"], "post_id": post["id"]}] if post.get("question") else []
    questions = []
    for part in group["questions"]:
        shared = {
            field: "\n\n".join(text for text in (group.get(field), part.get(field)) if text)
            for field in ("resolution_criteria", "fine_print", "description")
        }
        questions.append({**part, **shared, "post_id": post["id"]})
    return questions


def details(question: dict) -> dict:
    """The full, current version of a question. The list can leave fields out."""
    post = _call("GET", f"/posts/{question['post_id']}/")
    current = next(q for q in _questions(post) if q["id"] == question["id"])
    return {**current, "update_near_close": question.get("update_near_close", False)}


def deadline(question: dict) -> datetime | None:
    """When the standing forecast is scored. This can be before the question closes."""
    times = [question.get("spot_scoring_time"), question.get("scheduled_close_time")]
    return min((datetime.fromisoformat(t.replace("Z", "+00:00")) for t in times if t), default=None)


def needs_forecast(question: dict) -> bool:
    """True for a new question, and once more near the deadline where updates are allowed."""
    latest = (question.get("my_forecasts") or {}).get("latest") or {}
    if latest.get("forecast_values") is None:
        return True
    end = deadline(question)
    if not question.get("update_near_close") or end is None:
        return False
    window_opens = end - UPDATE_WINDOW
    return latest["start_time"] < window_opens.timestamp() <= datetime.now(timezone.utc).timestamp()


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
