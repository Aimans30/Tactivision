"""Load a Cricsheet JSON zip into DuckDB.

The archive is read in memory and never extracted. The database is built beside
the target and swapped in only after a complete load.
"""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import duckdb
import pyarrow as pa

from tactivision.cricket import SCHEMA_VERSION
from tactivision.cricket.history import build_history
from tactivision.cricket.parse import parse_match

_STR, _INT, _BOOL = pa.string(), pa.int32(), pa.bool_()

SCHEMAS: dict[str, pa.Schema] = {
    "matches": pa.schema(
        [
            ("match_id", _STR), ("match_type", _STR), ("team_type", _STR), ("gender", _STR),
            ("balls_per_over", _INT), ("start_date", pa.date32()), ("end_date", pa.date32()), ("season", _STR),
            ("event_name", _STR), ("venue", _STR), ("city", _STR), ("team1", _STR),
            ("team2", _STR), ("toss_winner", _STR), ("toss_decision", _STR), ("winner", _STR),
            ("tiebreak_winner", _STR), ("result", _STR), ("method", _STR), ("by_runs", _INT),
            ("by_wickets", _INT), ("by_innings", _INT), ("scheduled_overs", _INT),
        ]
    ),
    "innings": pa.schema(
        [
            ("match_id", _STR), ("innings_no", _INT), ("batting_team", _STR),
            ("bowling_team", _STR), ("super_over", _BOOL), ("declared", _BOOL),
            ("forfeited", _BOOL), ("penalty_runs_pre", _INT), ("penalty_runs_post", _INT),
            ("target_runs", _INT), ("target_overs", pa.float64()),
        ]
    ),
    "deliveries": pa.schema(
        [
            ("match_id", _STR), ("innings_no", _INT), ("over_no", _INT), ("seq", _INT),
            ("batter", _STR), ("batter_id", _STR), ("bowler", _STR), ("bowler_id", _STR),
            ("non_striker", _STR), ("non_striker_id", _STR), ("runs_batter", _INT),
            ("runs_extras", _INT), ("runs_total", _INT), ("non_boundary", _BOOL),
            ("wides", _INT), ("noballs", _INT), ("byes", _INT), ("legbyes", _INT),
            ("penalty", _INT),
        ]
    ),
    "wickets": pa.schema(
        [
            ("match_id", _STR), ("innings_no", _INT), ("seq", _INT), ("kind", _STR),
            ("player_out", _STR), ("player_out_id", _STR), ("fielders", _STR),
        ]
    ),
    "match_players": pa.schema(
        [("match_id", _STR), ("team", _STR), ("player", _STR), ("player_id", _STR)]
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _flush(con: duckdb.DuckDBPyConnection, buffers: dict[str, list[dict]]) -> None:
    for table, rows in buffers.items():
        if not rows:
            continue
        con.register("batch", pa.Table.from_pylist(rows, schema=SCHEMAS[table]))
        con.execute(f"INSERT INTO {table} SELECT * FROM batch")
        con.unregister("batch")
        rows.clear()


def _load_names(con: duckdb.DuckDBPyConnection, names_csv: Path) -> None:
    """Alternative player names from the Cricsheet register, if it was downloaded."""
    con.execute("CREATE TABLE player_names (player_id VARCHAR, name VARCHAR)")
    if not names_csv.is_file():
        return
    with names_csv.open(encoding="utf-8", newline="") as handle:
        rows = [{"player_id": r["identifier"], "name": r["name"]} for r in csv.DictReader(handle)]
    if rows:
        con.register("names_batch", pa.Table.from_pylist(rows))
        con.execute("INSERT INTO player_names SELECT player_id, name FROM names_batch")
        con.unregister("names_batch")


def ingest_archive(
    archive: Path | str,
    database: Path | str,
    *,
    batch_matches: int = 500,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Build ``database`` from ``archive`` and return counts plus rejected files."""
    archive, database = Path(archive), Path(database)
    if not archive.is_file():
        raise FileNotFoundError(f"Cricsheet archive not found: {archive}")
    database.parent.mkdir(parents=True, exist_ok=True)
    building = database.with_name(database.name + ".building")
    building.unlink(missing_ok=True)

    failures: list[str] = []
    loaded = 0
    con = duckdb.connect(str(building))
    try:
        for table, schema in SCHEMAS.items():
            con.register("empty", schema.empty_table())
            con.execute(f"CREATE TABLE {table} AS SELECT * FROM empty")
            con.unregister("empty")
        buffers: dict[str, list[dict]] = {table: [] for table in SCHEMAS}
        with zipfile.ZipFile(archive) as bundle:
            names = sorted(n for n in bundle.namelist() if n.endswith(".json"))
            for name in names:
                try:
                    rows = parse_match(Path(name).stem, json.loads(bundle.read(name)))
                except (ValueError, KeyError, TypeError) as exc:
                    failures.append(f"{name}: {type(exc).__name__}: {exc}")
                    continue
                for table, items in rows.items():
                    buffers[table].extend(items)
                loaded += 1
                if loaded % batch_matches == 0:
                    _flush(con, buffers)
                    if progress:
                        progress(f"loaded {loaded}/{len(names)} matches")
        _flush(con, buffers)
        if loaded == 0:
            raise ValueError(f"No matches could be loaded from {archive.name}")
        _load_names(con, archive.with_name("names.csv"))
        con.execute(
            "CREATE TABLE ingest_meta AS SELECT ? AS schema_version, ? AS source_file, "
            "? AS source_sha256, ? AS ingested_at, ? AS matches_loaded, ? AS matches_failed",
            [
                SCHEMA_VERSION,
                archive.name,
                _sha256(archive),
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                loaded,
                len(failures),
            ],
        )
        build_history(con)
        counts = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in SCHEMAS}
    except BaseException:
        con.close()
        building.unlink(missing_ok=True)
        raise
    con.close()
    building.replace(database)
    return {"counts": counts, "failures": failures, "database": str(database)}
