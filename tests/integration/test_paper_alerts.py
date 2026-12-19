import sqlite3
from unittest.mock import Mock

import pytest

from app.paper_alerts import Alerts


@pytest.mark.parametrize("enabled", [True, False])
def test_delivery(tmp_path, monkeypatch, enabled):
    monkeypatch.setenv("PAPER_ENABLE_EMAIL", "yes" if enabled else "no")
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE alerts(id INTEGER PRIMARY KEY,stamp TEXT,reason TEXT)")
    send = Mock()
    alerts = Alerts(db, tmp_path, send)
    alerts.record("stale")
    alerts.record("missing")
    alerts.flush()
    Alerts(db, tmp_path, send).flush()
    if enabled:
        send.assert_called_once_with(2)
    else:
        send.assert_not_called()
    db.close()


def test_failure_retries_without_logging_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_ENABLE_EMAIL", "yes")
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE alerts(id INTEGER PRIMARY KEY,stamp TEXT,reason TEXT)")
    send = Mock(side_effect=[RuntimeError("private details"), None])
    alerts = Alerts(db, tmp_path, send)
    alerts.record("offline")
    alerts.flush()
    alerts.flush()
    assert send.call_count == 1
    state = (tmp_path / "notifications.json").read_text()
    assert "private details" not in state and "retry pending" in state
    alerts.next_attempt = 0
    alerts.flush()
    assert send.call_count == 2
    db.close()
