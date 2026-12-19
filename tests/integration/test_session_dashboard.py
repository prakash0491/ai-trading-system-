import json
import sqlite3
from types import SimpleNamespace

from app.paper_portfolio import Portfolio
from app.session_dashboard import update


def test_dashboard(tmp_path):
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE alerts(id INTEGER,stamp TEXT,reason TEXT)")
    db.execute("INSERT INTO alerts VALUES(1,'test','<offline>')")
    (tmp_path / "health.json").write_text(json.dumps(dict(state="active", timestamp="test")))
    fleet = SimpleNamespace(last="", latest=[], db=db, books=[Portfolio(5, "TECHNICAL", 1000)])
    update(tmp_path, fleet)
    assert json.loads((tmp_path / "portfolios.json").read_text())["paper_only"]
    page = (tmp_path / "dashboard.html").read_text(encoding="utf-8")
    assert "&lt;offline&gt;" in page and "<offline>" not in page
    assert "TECHNICAL" in page and "refresh" in page and "1,000" in page
    db.close()
