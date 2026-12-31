# AI Cricket Analyst

A chat page (`/analyst/`) where Gemini answers questions by calling a fixed set of read-only
tools. The model has no SQL, file or network access of its own.

## Setup

1. Get a key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env` and set both values:

   ```
   GEMINI_API_KEY=your-key
   TACTIVISION_ANALYST_TOKEN=a-random-secret-of-24-or-more-characters
   ```

   Generate the token with `python -c "import secrets; print(secrets.token_urlsafe(32))"`.
3. Install and build the data (once):

   ```
   pip install -e ".[web,cricket,ml,video]"
   python scripts/cricket_ingest.py --download   # statistics and scorecards
   python scripts/cricket_train.py               # only for delivery predictions
   ```

4. Run `python scripts/run_app.py`, open <http://127.0.0.1:8000/analyst/> and enter the token.
   Video questions also need `python scripts/video_worker.py` (see [VIDEO.md](VIDEO.md)).

`run_app.py` reads `.env`; variables already set in the environment win. If you start
`uvicorn` yourself, set the variables in the environment.

## What it can look up

| Tool | Returns |
|---|---|
| `search_players`, `player_statistics`, `compare_players` | Batting and bowling figures by format and team type |
| `find_matches`, `match_scorecard` | Recent matches and full scorecards |
| `explain_delivery` | Run and wicket probabilities before one men's T20 delivery, with TreeSHAP contributions |
| `list_video_analyses`, `video_analysis` | Tracking coverage, tracking loss, pose coverage and movement timeline |

Every answer lists the calls made, with source, sample size, limitations and raw data. These
are attached by the server, not written by the model.

## How far to trust an answer

- The server checks that each figure written in digits appears in the data looked up for that
  question (rounding and percentages allowed). If not, the model gets one chance to fix it,
  then the answer is withheld.
- That check **cannot** tell whether a real figure is attached to the right player or measure,
  and ignores numbers written as words and all non-numeric claims. Check the sources.
- The model is told never to name shot types or judge technique, because the system can do
  neither. This is an instruction, not a guarantee.
- SHAP values explain the model's raw score before calibration. They are not probability points
  and not causes. Predictions for matches before 2026 are in-sample, and the answer says so.

## Access and limits

Every call to Gemini needs `Authorization: Bearer <token>`. Without a key, or with a token
shorter than 24 characters, the analyst is off. The same token gates Gemini wording on the
football `POST /api/matches/{id}/ask`; without it that endpoint answers as before, without
Gemini.

| Variable | Default | Meaning |
|---|---|---|
| `TACTIVISION_LLM_MODEL` | `gemini-3.5-flash-lite` | Model name |
| `TACTIVISION_LLM_TIMEOUT_SECONDS` | 30 | Per Gemini request |
| `TACTIVISION_LLM_MAX_OUTPUT_TOKENS` | 1024 | Per Gemini request |
| `TACTIVISION_ANALYST_PER_MINUTE` | 10 | Questions, whole server |
| `TACTIVISION_ANALYST_PER_DAY` | 100 | Questions, UTC day |
| `TACTIVISION_ANALYST_TOKENS_PER_DAY` | 500000 | Input plus output tokens, UTC day |

One question makes at most 6 Gemini requests and 8 tool calls. The token budget is checked
before each request, so it can be passed by one request per question in progress. Counts are
kept in `data/analyst/usage.sqlite`; on a host with a temporary disk they reset when the disk
does, so also set a limit on the Google side.

The token is one shared password: no user accounts, no lockout. Send it only over HTTPS or
localhost. To revoke it, change it and restart.

## Cost

Prices for `gemini-3.5-flash-lite` as reported on 2026-12-31 by third-party trackers: about
$0.30 per million input tokens and $2.50 per million output tokens. **Check
[Google's pricing page](https://ai.google.dev/gemini-api/docs/pricing) before relying on
them.** There is also a free tier with its own, lower rate limits.

Questions tried locally used 2,600 to 12,000 tokens, mostly input, which at those prices is
well under one US cent each. The default daily budget of 500,000 tokens would cost at most
about $1.25 if every token were output, and far less in practice.

## Data sent to Google

Your question, up to four earlier exchanges, and the tool results used: Cricsheet figures, model
outputs, and video job ids, dates, tracking summaries and timelines. Video files, frames,
keypoints and file names are not sent, and no tool reads `data/private/`. On the free tier
Google's terms allow using this content to improve its products; on the paid tier they do not.

## Deployment

The Docker image contains neither the cricket database nor the model libraries or weights, so
a deployed analyst has little to answer from without further work. Docker and Render have not
been tested with this feature.
