# Forecast bot

A small bot for the [Metaculus FutureEval](https://www.metaculus.com/futureeval/) bot tournaments and the quarterly Market Pulse Challenge. Every 20 minutes it looks for questions that need a forecast. For each one, two Claude models research the web on their own. The bot averages their answers, posts the result and adds the reasoning as a private comment.

It uses only the Python standard library and the `claude` command.

## How it works

| File | Job |
|---|---|
| `main.py` | Finds questions, runs the agents, posts |
| `agent.py` | The prompt, the answer format and the `claude -p` call |
| `distribution.py` | Turns percentiles into a curve that Metaculus accepts, and averages runs |
| `metaculus.py` | The API calls |

- The agent can only search the web and read pages. It has no shell, no files and no keys.
- It is told not to look for other forecasts of the same question on Metaculus.
- In MiniBench and the season tournament, each question gets one forecast. It is never changed later.
- In Market Pulse, only the forecast standing at the end counts. Each question gets one when it opens and one more in its last two hours.
- In a group of questions, each open subquestion gets its own forecast and its own comment.
- An answer that breaks a Metaculus limit is sent back once with the reason. If it is still wrong, nothing is posted and the next run tries again.
- Run logs on GitHub are public, so they never show a forecast.

## Set up

1. Make a bot account at [metaculus.com/futureeval/participate](https://www.metaculus.com/futureeval/participate/) and copy its token.
2. Run `claude setup-token` and copy that token. It uses your Claude plan and lasts one year.
3. Add both as repository secrets: `METACULUS_TOKEN` and `CLAUDE_CODE_OAUTH_TOKEN`.
4. Open Actions, choose **Forecast**, then **Run workflow**. By default this uses the testing area, which is not scored.
5. When that works, add a repository variable `BOT_ENABLED` with the value `true`. Delete it to stop the bot.

Optional variables: `TOURNAMENTS` (comma-separated) and `AGENTS` (comma-separated `model:effort`, one run each). The season and Market Pulse names change each time, for example `market-pulse-27q2`, so change `TOURNAMENTS` or its default in `main.py` when a new one starts.

## Tests

```bash
python -m unittest discover -s tests
```
