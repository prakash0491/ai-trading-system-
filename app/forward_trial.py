"""Optional independent capture of a single predeclared paper strategy."""

from contextlib import closing
from hashlib import sha256
import json
import sqlite3

from app import paper_trial
from app.backtesting.engine import BacktestEngine
from app.config import Settings
from app.paper_monitor import publish
from app.trading.journal import encode


def settings_for(config):
    settings = Settings(_env_file=None, ENVIRONMENT="paper", PAPER_TRADING=True)
    if config["instruments"].get(settings.SYMBOL) != settings.SYMBOL_TOKEN:
        raise ValueError("Frozen symbol and token must match the watchlist")
    return settings


def initialize_trial(directory, config):
    settings = settings_for(config)
    folder = directory / "trial"
    folder.mkdir()
    with closing(sqlite3.connect(folder / "trial.sqlite")) as db:
        paper_trial.initialize(
            db, settings, config["trial_mode"], config["dates"], source=config["code"]
        )


def interrupt(db, observations, reason):
    with db:
        db.execute("INSERT OR IGNORE INTO interruptions VALUES (?)", (reason,))
    with observations:
        observations.execute(
            "INSERT INTO alerts(stamp,reason) VALUES (?,?)", (paper_trial.now().isoformat(), reason)
        )


def follow_trial(directory, config, done):
    """Read only new arrivals. A missed deadline permanently disqualifies this trial."""
    folder = directory / "trial"
    settings = settings_for(config)
    mode = config["trial_mode"]
    engine = BacktestEngine(settings)
    path = (folder / "trial.sqlite").resolve().as_uri() + "?mode=rw"
    with (
        closing(sqlite3.connect(path, uri=True)) as db,
        closing(sqlite3.connect(directory / "observations.sqlite")) as observations,
    ):
        header = paper_trial.header_for(db, settings)
        if (
            header.get("source") != config["code"]
            or header["dates"] != config["dates"]
            or header["policy"]["mode"] != mode
        ):
            raise ValueError("Trial and observation plan differ")
        if db.execute("SELECT 1 FROM interruptions").fetchone():
            return
        events = paper_trial.read_events(db)
        symbol = settings.SYMBOL
        saved = observations.execute(
            "SELECT stamp,payload FROM bars WHERE kind='observed' AND symbol=? ORDER BY stamp LIMIT ?",
            (symbol, len(events)),
        )
        for event in events:
            row = saved.fetchone()
            if (
                row is None
                or row[0] != event["stamp"]
                or sha256(encode(json.loads(row[1])).encode()).hexdigest() != event["source_digest"]
            ):
                interrupt(db, observations, "Interrupted trial: earlier observation changed")
                return
        saved.close()
        last = events[-1] if events else None
        if last and (last["stamp"][11:16] == "15:10" or last["suspended"]):
            publish(folder, settings)
            if last["suspended"] and not last["exposed"]:
                return
        for key, adapter in [("CHRONOS", engine.chronos), ("TIMESFM", engine.timesfm)]:
            if key in mode and not adapter.load_model():
                interrupt(db, observations, "Interrupted trial: frozen paper model unavailable")
                return
        while True:
            final = done.is_set()
            row = observations.execute(
                "SELECT stamp,kind,payload FROM bars WHERE symbol=? AND stamp>? AND kind!='warmup' "
                "ORDER BY stamp LIMIT 1",
                (symbol, last["stamp"] if last else ""),
            ).fetchone()
            if row is None:
                if final:
                    return
                done.wait(0.25)
                continue
            stamp, kind, payload = row
            try:
                values = json.loads(payload)
                if kind != "observed" or values["timestamp"] != stamp or values["symbol"] != symbol:
                    raise ValueError("Missing trial observation")
                last = paper_trial.capture(
                    db,
                    settings,
                    folder / "paper.sqlite",
                    values,
                    engine=engine,
                    source=config["code"],
                    halt=(directory / "HALT").exists(),
                )
            except (ValueError, KeyError, TypeError):
                interrupt(db, observations, "Interrupted trial: missing, invalid or late observation")
                publish(folder, settings)
                return
            if last["suspended"]:
                with observations:
                    observations.execute(
                        "INSERT INTO alerts(stamp,reason) VALUES (?,?)",
                        (stamp, "Frozen paper trial suspended"),
                    )
            if stamp[11:16] == "15:10" or last["suspended"]:
                publish(folder, settings)
                if last["suspended"] and not last["exposed"]:
                    return
