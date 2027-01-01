import os
import random
import sys
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent
import distribution as dist
import main
import metaculus


def number_question(low=0.0, high=100.0, lower_open=True, upper_open=True, zero=None, bins=None, kind="numeric"):
    return {
        "id": 1, "post_id": 2, "type": kind, "title": "T", "status": "open",
        "open_lower_bound": lower_open, "open_upper_bound": upper_open,
        "scaling": {"range_min": low, "range_max": high, "zero_point": zero, "inbound_outcome_count": bins},
    }


def height(cdf, question, value):
    s = question["scaling"]
    t = dist.to_location(value, s["range_min"], s["range_max"], s["zero_point"]) * (len(cdf) - 1)
    i = min(int(t), len(cdf) - 2)
    return cdf[i] + (cdf[i + 1] - cdf[i]) * (t - i)


class Curves(unittest.TestCase):
    def test_curve_passes_close_to_the_percentiles_given(self):
        for zero in (None, -10.0):
            q = number_question(zero=zero)
            want = {5: 20, 10: 25, 20: 31, 40: 40, 50: 45, 60: 50, 80: 62, 90: 71, 95: 78}
            cdf = dist.cdf_from_percentiles(want, q)
            for p, v in want.items():
                self.assertAlmostEqual(height(cdf, q, v), p / 100, delta=0.015)

    def test_random_answers_always_give_a_curve_metaculus_accepts(self):
        rng = random.Random(7)
        for _ in range(3000):
            low = rng.uniform(-1000, 1000)
            high = low + 10 ** rng.uniform(-3, 7)
            zero = low - (high - low) * 10 ** rng.uniform(-3, 1) if rng.random() < 0.3 else None
            bins = rng.choice([None, None, 4, 11, 60, 150])
            q = number_question(low, high, rng.random() < 0.5, rng.random() < 0.5, zero, bins)
            middle = rng.uniform(low, high)
            width = (high - low) * 10 ** rng.uniform(-6, 0.3)
            values = sorted(rng.gauss(middle, width) for _ in agent.PERCENTILES)
            if rng.random() < 0.3:
                values[3:8] = [values[3]] * 5
            try:
                cdf = dist.cdf_from_percentiles(dict(zip(agent.PERCENTILES, values)), q)
            except dist.BadForecast:
                self.assertGreater(width, (high - low) * 0.2)  # only a hugely spread answer may be refused
                continue
            dist.check_cdf(cdf, q)

    def test_wrong_units_are_refused_not_posted(self):
        with self.assertRaises(dist.BadForecast):
            dist.cdf_from_percentiles({10: 4e6, 50: 5e6, 90: 6e6}, number_question(0, 10))

    def test_falling_values_are_refused(self):
        with self.assertRaises(dist.BadForecast):
            dist.cdf_from_percentiles({10: 5, 50: 4, 90: 6}, number_question())

    def test_result_beyond_an_open_bound_keeps_its_probability(self):
        q = number_question(0, 100)
        cdf = dist.cdf_from_percentiles({10: 80, 30: 95, 50: 110, 70: 125, 90: 150}, q)
        self.assertAlmostEqual(1 - cdf[-1], 0.63, delta=0.05)

    def test_discrete_outcomes_land_in_their_own_bin(self):
        q = number_question(-0.5, 4.5, False, True, None, 5, "discrete")
        self.assertEqual(dist.discrete_values(q), [0, 1, 2, 3, 4])
        cdf = dist.cdf_from_outcomes({0: 0.5, 1: 0.3, 2: 0.1, 3: 0.04, 4: 0.01}, 0, 0.05, q)
        steps = [b - a for a, b in zip(cdf, cdf[1:])]
        for got, want in zip(steps + [1 - cdf[-1]], [0.5, 0.3, 0.1, 0.04, 0.01, 0.05]):
            self.assertAlmostEqual(got, want, delta=0.01)

    def test_impossible_outcome_is_refused(self):
        q = number_question(-0.5, 4.5, False, False, None, 5, "discrete")
        with self.assertRaises(dist.BadForecast):
            dist.cdf_from_outcomes({7: 1.0}, 0, 0, q)


class Pooling(unittest.TestCase):
    def test_binary_never_reaches_zero_or_one(self):
        self.assertEqual(dist.pool_binary([0.0, 0.0]), 0.01)
        self.assertEqual(dist.pool_binary([1.0]), 0.99)
        self.assertAlmostEqual(dist.pool_binary([0.2, 0.8]), 0.5)

    def test_options_add_up_to_one_with_a_floor(self):
        out = dist.pool_options([{"a": 1.0, "b": 0.0, "c": 0.0}], ["a", "b", "c"])
        self.assertAlmostEqual(sum(out.values()), 1, places=9)
        self.assertGreater(min(out.values()), 0.009)


class Safety(unittest.TestCase):
    def test_agent_never_sees_our_keys_or_a_shell(self):
        seen = {}

        def fake_run(command, **kwargs):
            seen.update(kwargs, command=command)
            return mock.Mock(stdout='{"structured_output": {"probability_yes": 0.4, "reasoning": "r", "sources": []}}')

        with mock.patch.dict(os.environ, {"METACULUS_TOKEN": "secret-1", "GITHUB_TOKEN": "secret-2"}), \
             mock.patch("agent.subprocess.run", fake_run):
            agent.ask({"type": "binary", "title": "T"}, "m", "high")
        self.assertNotIn("secret-1", str(seen))
        self.assertNotIn("secret-2", str(seen))
        self.assertEqual(seen["command"][seen["command"].index("--tools") + 1], "WebSearch,WebFetch")

    def test_bad_answer_is_sent_back_once_with_the_reason(self):
        q = {"type": "multiple_choice", "title": "T", "options": ["a", "b"]}
        answers = [
            ({"options": [{"option": "a", "probability": 0.9}], "reasoning": "", "sources": []}, {}),
            ({"options": [{"option": "a", "probability": 0.9}, {"option": "b", "probability": 0.1}], "reasoning": "", "sources": []}, {}),
        ]
        with mock.patch("agent._claude", side_effect=answers) as call:
            value, _, _ = agent.ask(q, "m", "high")
        self.assertEqual(value, {"a": 0.9, "b": 0.1})
        self.assertIn("no probability: ['b']", call.call_args_list[1].args[0])


    def test_errors_do_not_carry_the_answer_into_public_logs(self):
        q = {"type": "multiple_choice", "title": "T", "options": ["a", "b"]}
        bad = ({"options": [{"option": "a", "probability": 0.4321}], "reasoning": "secret", "sources": []}, {})
        with mock.patch("agent._claude", return_value=bad), self.assertRaises(RuntimeError) as caught:
            agent.ask(q, "m", "high")
        self.assertNotIn("0.43", str(caught.exception))
        no_block = mock.Mock(stdout='{"result": "I say 43%", "subtype": "success"}', stderr="", returncode=0)
        with mock.patch("agent.subprocess.run", return_value=no_block), self.assertRaises(RuntimeError) as caught:
            agent.ask(q, "m", "high")
        self.assertNotIn("43", str(caught.exception))


class Flow(unittest.TestCase):
    q = {"id": 1, "post_id": 2, "type": "binary", "title": "T", "status": "open"}

    def test_a_question_is_never_forecast_twice(self):
        done = {**self.q, "my_forecasts": {"latest": {"forecast_values": [0.4, 0.6]}}}
        with mock.patch("metaculus.details", return_value=done), mock.patch("metaculus.post_forecast") as post:
            main.handle(self.q)
        post.assert_not_called()

    def test_one_failed_run_does_not_stop_the_forecast(self):
        good = (0.7, {"reasoning": "because", "sources": ["https://a.example"]}, {"api_price_usd": 0.1, "seconds": 5})
        with mock.patch("agent.ask", side_effect=[RuntimeError("limit"), good]), mock.patch("main.AGENTS", "a:high,b:max"):
            value, comment, usages = main.forecast(self.q)
        self.assertAlmostEqual(value, 0.7)
        self.assertIn("because", comment)

    def test_nothing_is_posted_when_every_run_fails(self):
        with mock.patch("metaculus.details", return_value=self.q), mock.patch("metaculus.post_forecast") as post, \
             mock.patch("agent.ask", side_effect=RuntimeError("limit")):
            with self.assertRaises(RuntimeError):
                main.handle(self.q)
        post.assert_not_called()

    def test_owner_is_only_alerted_when_a_question_is_about_to_be_missed(self):
        for hours, code in ((2.5, 0), (0.5, 1)):
            closes = (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat().replace("+00:00", "Z")
            q = {**self.q, "scheduled_close_time": closes}
            with mock.patch.dict(os.environ, {"METACULUS_TOKEN": "x"}), mock.patch("main.TOURNAMENTS", "a"), \
                 mock.patch("metaculus.open_questions", return_value=[q]), mock.patch("main.handle", side_effect=RuntimeError("limit")):
                self.assertEqual(main.main(), code)

    def test_a_missing_comment_always_alerts_the_owner(self):
        good = (0.7, {"reasoning": "because", "sources": []}, {"api_price_usd": 0.1, "seconds": 5})
        with mock.patch.dict(os.environ, {"METACULUS_TOKEN": "x"}), mock.patch("main.TOURNAMENTS", "a"), \
             mock.patch("metaculus.open_questions", return_value=[self.q]), mock.patch("metaculus.details", return_value=self.q), \
             mock.patch("metaculus.post_forecast"), mock.patch("metaculus.post_comment", side_effect=RuntimeError("500")), \
             mock.patch("agent.ask", return_value=good):
            self.assertEqual(main.main(), 1)

    def test_the_log_line_does_not_show_the_forecast(self):
        good = (0.7311, {"reasoning": "because", "sources": []}, {"api_price_usd": 0.1, "seconds": 5})
        with mock.patch("metaculus.details", return_value=self.q), mock.patch("metaculus.post_forecast"), \
             mock.patch("metaculus.post_comment"), mock.patch("agent.ask", return_value=good):
            line = main.handle(self.q)
        self.assertNotIn("73", line)
        self.assertNotIn("because", line)


def iso(hours):
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat().replace("+00:00", "Z")


def group_post(closes=3.0, forecast_hours_ago=None):
    """A group in the shape the API returns: rules on the group, range and times on each subquestion."""
    latest = None
    if forecast_hours_ago is not None:
        made = datetime.now(timezone.utc) - timedelta(hours=forecast_hours_ago)
        latest = {"start_time": made.timestamp(), "forecast_values": [0.1, 0.9]}

    def part(number, label, status, high):
        return {
            **number_question(0, high), "id": number, "title": f"Highest VIX? ({label})", "label": label, "status": status,
            "scheduled_close_time": iso(closes), "spot_scoring_time": iso(closes),
            "description": "", "resolution_criteria": "", "fine_print": f"Only {label}.", "my_forecasts": {"latest": latest},
        }

    return {
        "id": 9, "title": "Highest VIX?", "question": None,
        "group_of_questions": {
            "description": "About the VIX.", "resolution_criteria": "Resolves to the high.", "fine_print": "Cboe decides.",
            "questions": [part(91, "Week 1", "open", 50), part(92, "Week 2", "open", 80), part(93, "Week 3", "upcoming", 50)],
        },
    }


class GroupsAndUpdates(unittest.TestCase):
    def listed(self, tournament, post):
        with mock.patch("metaculus._call", return_value={"results": [post], "next": None}):
            return [q["id"] for q in metaculus.open_questions(tournament)]

    def run_bot(self, tournament, post):
        """One timer run against a fake server. Returns the forecasts and comments it was sent."""
        sent = {"/questions/forecast/": [], "/comments/create/": []}

        def server(method, path, body=None):
            if method == "POST":
                return sent[path].append(body)
            return {"results": [post], "next": None} if "?" in path else post

        good = ([0.5], {"reasoning": "because", "sources": []}, {"api_price_usd": 0.1, "seconds": 5})
        with mock.patch.dict(os.environ, {"METACULUS_TOKEN": "x"}), mock.patch("main.TOURNAMENTS", tournament), \
             mock.patch("metaculus._call", server), mock.patch("agent.ask", return_value=good), \
             mock.patch("agent.pool", side_effect=lambda values, question: [question["scaling"]["range_max"]]):
            self.assertEqual(main.main(), 0)
        return [b[0] for b in sent["/questions/forecast/"]], sent["/comments/create/"]

    def test_each_open_subquestion_gets_its_own_forecast_and_comment(self):
        forecasts, comments = self.run_bot("market-pulse-27q1", group_post())
        self.assertEqual({f["question"]: f["continuous_cdf"] for f in forecasts}, {91: [50], 92: [80]})
        self.assertEqual([c["on_post"] for c in comments], [9, 9])
        self.assertEqual({c["text"].split("\n")[0] for c in comments}, {"**Week 1**", "**Week 2**"})
        self.assertTrue(all(c["is_private"] for c in comments))

    def test_the_agent_reads_the_rules_of_the_group_and_of_the_subquestion(self):
        with mock.patch("metaculus._call", return_value={"results": [group_post()], "next": None}):
            text = agent.describe(metaculus.open_questions("market-pulse-27q1")[0])
        for part in ("Week 1", "Resolves to the high.", "Cboe decides.\n\nOnly Week 1.", "About the VIX."):
            self.assertIn(part, text)

    def test_market_pulse_is_updated_once_and_only_near_the_end(self):
        for closes, made, due in ((5, 40, False), (1.5, 40, True), (1.5, 0.2, False)):
            found = self.listed("market-pulse-27q1", group_post(closes, made))
            self.assertEqual(found, [91, 92] if due else [], (closes, made))

    def test_an_early_scoring_time_counts_as_the_end(self):
        post = group_post(closes=50, forecast_hours_ago=40)
        post["group_of_questions"]["questions"][0]["spot_scoring_time"] = iso(1)
        self.assertEqual(self.listed("market-pulse-27q1", post), [91])

    def test_other_tournaments_never_get_a_second_forecast(self):
        for tournament in ("minibench", "spring-futureeval-2027"):
            for closes in (2.9, 1.5, 0.1):
                done = group_post(closes, forecast_hours_ago=2.5)
                single = {"id": 9, "question": done["group_of_questions"]["questions"][0], "group_of_questions": None}
                for post in (done, single):
                    self.assertEqual(self.run_bot(tournament, post), ([], []))


if __name__ == "__main__":
    unittest.main()
