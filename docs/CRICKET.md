# Cricket statistics

Status: **statistics baseline and an offline delivery-outcome model**. No video analysis or AI
analyst exists yet, and the model is not exposed through the API or UI. The football features still work and have not been removed.

## Setup

```bash
python -m pip install -e ".[dev,web,cricket]"
python scripts/cricket_ingest.py --download   # ~150 MB download, builds data/cricket/cricket.duckdb
python scripts/run_app.py                     # http://127.0.0.1:8000/cricket/
```

Building the database takes several minutes. Without `--download` the existing archive in
`data/raw/cricsheet/` is reused. `TACTIVISION_CRICKET_DB` overrides the database path. A rebuild
replaces the database only after a complete load.

In Docker the database is not part of the image (these two commands have not been tested yet):

```bash
docker build -t tactivision .
docker run -p 8000:8000 tactivision sh -c \
  "python scripts/cricket_ingest.py --download && ./scripts/docker_entrypoint.sh"
```

## Data and attribution

Ball-by-ball data and the player register come from [Cricsheet](https://cricsheet.org), made
available under the
[Open Data Commons Attribution License (ODC-By) v1.0](https://opendatacommons.org/licenses/by/1-0/).
Any public use of the data, or of anything produced from it, must credit Cricsheet. The dashboard
and `/api/cricket/status` show this credit.

Coverage is what Cricsheet holds, not complete career records. Cricsheet also
[withholds matches](https://cricsheet.org/withheld-matches) involving the Afghanistan men's team
and the Afghanistan Premier League, so players' figures from those matches are missing.

`tests/data/published_scorecards.json` holds figures from Wikipedia scorecard tables
(CC BY-SA 4.0); each entry records its source page.

## UJ-AQA-CricketVision: private

[UJ-AQA-CricketVision](https://github.com/dvanderhaar/uj-aqa-cricketvision) states no licence.
Until the authors grant permission:

- Keep the dataset and **everything derived from it** (clips, frames, keypoints, features, trained
  weights, predictions, sample images) under `data/private/`, which Git and Docker ignore.
- Do not commit, publish, deploy or share any of it.
- Cite the dataset paper in any write-up of results.

It is not used by anything in the statistics baseline.

## Delivery-outcome model (men's T20)

Predicts wicket probability and runs for a delivery from what was known before it was bowled.
Results: [report](results/cricket_delivery_v1-84673f6938af/REPORT.md). It beats historical-frequency
and player-adjusted baselines on 2026 matches by a small margin.

```bash
python -m pip install -e ".[dev,web,ml]"
python scripts/cricket_train.py                                   # needs the database
python scripts/cricket_predict.py --match 1415755 --innings 2 --seq 100
```

- Settings, including split dates and the success rule, are in `configs/cricket_delivery_v1.json`.
- Model files go to `data/cricket/models/<run id>/` (not in Git); reports to `docs/results/<run id>/`.
- The run id is a hash of the data archive, the configuration and the feature code.
- After changing features or rebuilding from a newer archive, retrain.
- A database built before schema version 3 must be rebuilt with `scripts/cricket_ingest.py`,
  and so must one built before a change to `history.py`.

**What a prediction may use.** Earlier deliveries of the same match, and matches that ended at
least one full day before this match's start date. Cricsheet has no start times, so a match dated
the previous day in another time zone may still have been in progress. Player, venue and league
history is precomputed at ingest (`tactivision/cricket/history.py`); training and prediction run
the same query. `scripts/cricket_parity.py` compares features with an earlier commit's code, for
changes that should not alter any value.

## Scoring conventions

| Item | Rule |
|------|------|
| Balls faced | Excludes wides; includes no-balls |
| Bowler runs | Batter runs + wides + no-balls (not byes, leg-byes, penalties) |
| Bowler wickets | Bowled, caught, LBW, stumped, caught and bowled, hit wicket |
| Not a dismissal | Retired hurt, retired not out |
| Economy | Runs per six balls, including in The Hundred |
| Overs | From the over numbering, so a miscounted over still counts as one |
| Super overs | Shown on scorecards, excluded from career figures |
| Formats | Never pooled: each line is one format and team type |

## API

| Endpoint | Returns |
|----------|---------|
| `GET /api/cricket/status` | Readiness, coverage dates, data hash, attribution |
| `GET /api/cricket/players?q=` | Players by scorecard or registered name |
| `GET /api/cricket/players/{id}/batting` | Batting by format |
| `GET /api/cricket/players/{id}/bowling` | Bowling by format |
| `GET /api/cricket/matches` | Matches, newest first (`team`, `limit`, `offset`) |
| `GET /api/cricket/matches/{id}` | Full scorecard |

Player and match endpoints accept `match_type`, `team_type`, `gender`, `date_from` and `date_to`
(player search does not). Responses are typed in `tactivision/cricket/models.py`.

## Checking the numbers

```bash
python scripts/cricket_compare_scorecards.py          # against the stored published figures
python scripts/cricket_compare_scorecards.py --fetch  # re-download them first
```

The script compares eight international matches (five limited-overs, three Tests), checks that the
career queries narrowed to each match day reproduce those scorecards, and checks that
every "won by N runs" margin equals the difference between the two totals. Differences it has been
told about are listed in the script with their reason; any other difference makes it fail.

- Two published figures are Wikipedia typos (Haris Rauf, 2022 T20 final; Marco Jansen, 2025 WTC
  final), shown by the arithmetic of the same tables.
- Four Cricsheet matches (1318396, 1495657, 1506668, 1536405) record a run margin one away from
  their own deliveries. The data is loaded as published.

## Known limitations

- Player search finds scorecard names ("V Kohli") and names in the Cricsheet register. Some newer
  names, such as "Nat Sciver-Brunt", are not there.
- Scorecards omit players who did not bat, and fall of wickets.
- Figures have not been compared with official career records.
