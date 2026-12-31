"""Turn an agent's answer into the exact numbers Metaculus accepts.

The bounds, minimum step and maximum step follow the "CDF generation details"
in the Metaculus API docs. `standardize` is adapted from
github.com/Metaculus/metac-bot-template (MIT, Copyright (c) 2024 Metaculus).
"""

from __future__ import annotations

import math
from bisect import bisect_right

DEFAULT_POINTS = 201
MAX_STEP = 0.2  # at 200 bins; scales with the number of bins
EVEN_SHARE = 0.011  # spread evenly over the range. Metaculus needs 0.01; the rest is for rounding
MIN_GAP = 1e-6  # smallest gap between two percentile positions, as a share of the range


class BadForecast(ValueError):
    """The answer cannot be posted. The message says which rule it broke."""


def to_location(value: float, low: float, high: float, zero: float | None) -> float:
    """Position of a real value on the question's axis: 0 is range_min, 1 is range_max."""
    if zero is None:
        return (value - low) / (high - low)
    ratio = (high - zero) / (low - zero)
    inside = (value - low) * (ratio - 1) / (high - low) + 1
    if inside <= 0:  # at or beyond the zero point of a log axis
        return -5.0
    return math.log(inside) / math.log(ratio)


def _logit(p: float) -> float:
    return math.log(p / (1 - p))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    return math.exp(z) / (1 + math.exp(z))


def _monotone_slopes(x: list[float], y: list[float]) -> list[float]:
    """Fritsch-Carlson slopes, so the curve never turns back between points."""
    n = len(x)
    d = [(y[i + 1] - y[i]) / (x[i + 1] - x[i]) for i in range(n - 1)]
    m = [d[0]] + [0.0] * (n - 2) + [d[-1]]
    for i in range(1, n - 1):
        h0, h1 = x[i] - x[i - 1], x[i + 1] - x[i]
        w0, w1 = 2 * h1 + h0, h1 + 2 * h0
        m[i] = (w0 + w1) / (w0 / d[i - 1] + w1 / d[i])
    return m


def cdf_from_percentiles(percentiles: dict[float, float], question: dict) -> list[float]:
    """Smooth curve through the percentiles, with logistic tails outside them."""
    low, high, zero = _range(question)
    points = sorted((float(p) / 100, float(v)) for p, v in percentiles.items())
    if len(points) < 3:
        raise BadForecast("Give at least 3 percentiles.")
    if any(not 0 < p < 1 for p, _ in points):
        raise BadForecast("Percentiles must be between 0 and 100, not including either.")
    if any(not math.isfinite(v) for _, v in points):
        raise BadForecast("Every percentile value must be a finite number.")
    if any(b[1] < a[1] for a, b in zip(points, points[1:])):
        raise BadForecast("Percentile values must not go down as the percentile goes up.")

    x = [to_location(v, low, high, zero) for _, v in points]
    if x[0] > 3 or x[-1] < -2:
        raise BadForecast(f"All values are far outside the question range {low} to {high}. Check the units.")
    for i in range(1, len(x)):
        x[i] = max(x[i], x[i - 1] + MIN_GAP)
    y = [_logit(p) for p, _ in points]
    m = _monotone_slopes(x, y)

    size = cdf_size(question)
    raw = []
    for k in range(size):
        t = k / (size - 1)
        if t <= x[0]:
            z = y[0] + m[0] * (t - x[0])
        elif t >= x[-1]:
            z = y[-1] + m[-1] * (t - x[-1])
        else:
            i = bisect_right(x, t) - 1
            h = x[i + 1] - x[i]
            s = (t - x[i]) / h
            z = (
                y[i] * (1 + 2 * s) * (1 - s) ** 2
                + h * m[i] * s * (1 - s) ** 2
                + y[i + 1] * s * s * (3 - 2 * s)
                + h * m[i + 1] * s * s * (s - 1)
            )
        raw.append(_sigmoid(max(-40.0, min(40.0, z))))
    return standardize(raw, question)


def discrete_values(question: dict) -> list[float]:
    """The real outcomes of a discrete question. Each sits in the middle of its bin."""
    low, high, _ = _range(question)
    n = cdf_size(question) - 1
    step = (high - low) / n
    return [round(low + step * (i + 0.5), 10) for i in range(n)]


def cdf_from_outcomes(outcomes: dict[float, float], below: float, above: float, question: dict) -> list[float]:
    """For discrete questions with few outcomes: one probability per outcome."""
    values = discrete_values(question)
    step = values[1] - values[0] if len(values) > 1 else 1.0
    mass = [0.0] * len(values)
    for value, p in outcomes.items():
        i = round((value - values[0]) / step)
        if not 0 <= i < len(values) or abs(values[i] - value) > step * 0.01:
            raise BadForecast(f"{value} is not a possible outcome. Use only: {values}")
        if p < 0:
            raise BadForecast("Probabilities must not be negative.")
        mass[i] += p
    below = max(0.0, below) if question["open_lower_bound"] else 0.0
    above = max(0.0, above) if question["open_upper_bound"] else 0.0
    total = below + above + sum(mass)
    if not 0.9 <= total <= 1.1:
        raise BadForecast(f"The probabilities add up to {total:.3f}. They must add up to 1.")
    raw, running = [below / total], below / total
    for p in mass:
        running += p / total
        raw.append(running)
    return standardize(raw, question)


def standardize(raw: list[float], question: dict) -> list[float]:
    """Apply the Metaculus limits: closed bounds, open-bound minimums, step sizes."""
    lower_open, upper_open = question["open_lower_bound"], question["open_upper_bound"]
    n = len(raw)
    bottom = 0.0 if lower_open else raw[0]
    top = 1.0 if upper_open else raw[-1]
    inside = top - bottom
    if inside <= 1e-9:
        raise BadForecast("Almost no probability is inside the question range. Check the units.")

    below, above = 0.001 * lower_open, 0.001 * upper_open

    def lift(height: float, t: float) -> float:
        h = (height - bottom) / inside
        return below + (1 - below - above - EVEN_SHARE) * h + EVEN_SHARE * t

    cdf = [lift(v, i / (n - 1)) for i, v in enumerate(raw)]
    steps = [b - a for a, b in zip(cdf, cdf[1:])]
    cap = max_step(n) * 0.95
    target = cdf[-1] - cdf[0]
    if max(steps) > cap:
        if cap * len(steps) < target:
            raise BadForecast("The range has too few bins for this forecast.")
        lo, hi = 1.0, 2.0
        while sum(min(cap, hi * s) for s in steps) < target:
            hi *= 2
        for _ in range(100):
            mid = (lo + hi) / 2
            if sum(min(cap, mid * s) for s in steps) < target:
                lo = mid
            else:
                hi = mid
        steps = [min(cap, hi * s) for s in steps]
        fix = target / sum(steps)
        steps = [s * fix for s in steps]
    out = [cdf[0]]
    for s in steps:
        out.append(out[-1] + s)
    if not upper_open:
        out[-1] = 1.0
    out = [round(v, 10) for v in out]
    check_cdf(out, question)
    return out


def check_cdf(cdf: list[float], question: dict) -> None:
    """Refuse anything Metaculus would refuse."""
    n = len(cdf)
    if n != cdf_size(question):
        raise BadForecast(f"The curve has {n} points. It needs {cdf_size(question)}.")
    if question["open_lower_bound"]:
        if cdf[0] < 0.001 - 1e-9:
            raise BadForecast("An open lower bound needs at least 0.1% below the range.")
    elif cdf[0] != 0:
        raise BadForecast("A closed lower bound needs 0% below the range.")
    if question["open_upper_bound"]:
        if cdf[-1] > 0.999 + 1e-9:
            raise BadForecast("An open upper bound needs at least 0.1% above the range.")
    elif cdf[-1] != 1:
        raise BadForecast("A closed upper bound needs 0% above the range.")
    least, most = 0.01 / (n - 1), max_step(n)
    for a, b in zip(cdf, cdf[1:]):
        if b - a < least:
            raise BadForecast("The curve is too flat in one place.")
        if b - a > most:
            raise BadForecast("The curve is too steep in one place.")


def max_step(points: int) -> float:
    return MAX_STEP * (DEFAULT_POINTS - 1) / (points - 1)


def cdf_size(question: dict) -> int:
    count = (question.get("scaling") or {}).get("inbound_outcome_count")
    return count + 1 if count else DEFAULT_POINTS


def _range(question: dict) -> tuple[float, float, float | None]:
    s = question["scaling"]
    return float(s["range_min"]), float(s["range_max"]), s.get("zero_point")


def pool_cdfs(cdfs: list[list[float]], question: dict) -> list[float]:
    """Average several curves. An average of valid curves is valid."""
    out = [round(sum(col) / len(col), 10) for col in zip(*cdfs)]
    check_cdf(out, question)
    return out


def pool_binary(ps: list[float]) -> float:
    """Average in log-odds, then keep away from 0 and 1: one sure miss costs more than it earns."""
    z = sum(_logit(min(0.995, max(0.005, p))) for p in ps) / len(ps)
    return round(min(0.99, max(0.01, _sigmoid(z))), 4)


def pool_options(runs: list[dict[str, float]], options: list[str]) -> dict[str, float]:
    mean = {o: sum(r[o] for r in runs) / len(runs) for o in options}
    floor = {o: max(0.01, v) for o, v in mean.items()}
    total = sum(floor.values())
    out = {o: round(v / total, 6) for o, v in floor.items()}
    biggest = max(out, key=out.get)
    out[biggest] = round(out[biggest] + 1 - sum(out.values()), 6)
    return out
