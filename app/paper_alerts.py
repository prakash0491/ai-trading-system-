"""Durable local notifications with optional, explicitly enabled TLS email delivery."""

import os
import smtplib
import ssl
from email.message import EmailMessage
from time import monotonic

from app.paper_monitor import atomic_write
from app.paper_trial import now
from app.trading.journal import encode


def send_summary(count, smtp=smtplib.SMTP_SSL):
    message = EmailMessage()
    message["Subject"] = "Paper monitor requires review"
    message["From"] = os.environ["PAPER_EMAIL_FROM"]
    message["To"] = os.environ["PAPER_EMAIL_TO"]
    message.set_content(f"{count} new paper monitoring alerts. Check the local dashboard.")
    with smtp(
        os.environ["PAPER_SMTP_HOST"], 465, timeout=5, context=ssl.create_default_context()
    ) as client:
        client.login(os.environ["PAPER_SMTP_USER"], os.environ["PAPER_SMTP_PASSWORD"])
        client.send_message(message)


class Alerts:
    def __init__(self, db, directory, send=send_summary):
        self.db = db
        self.directory = directory
        self.send = send
        self.next_attempt = 0
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS delivery (id INTEGER PRIMARY KEY, sent INTEGER)")
            db.execute("INSERT OR IGNORE INTO delivery VALUES(1,0)")

    def record(self, reason):
        with self.db:
            self.db.execute("INSERT INTO alerts(stamp,reason) VALUES (?,?)", (now().isoformat(), reason))

    def flush(self):
        sent = self.db.execute("SELECT sent FROM delivery WHERE id=1").fetchone()[0]
        count, last = self.db.execute(
            "SELECT count(*),max(id) FROM alerts WHERE id>?", (sent,)
        ).fetchone()
        if not count or monotonic() < self.next_attempt:
            return
        enabled = os.environ.get("PAPER_ENABLE_EMAIL") == "yes"
        state = "local"
        if enabled:
            self.next_attempt = monotonic() + 300
            try:
                self.send(count)
                state = "sent"
            except Exception:
                state = "retry pending"
        atomic_write(
            self.directory / "notifications.json",
            encode(dict(through=last, count=count, status=state, updated=now().isoformat())),
        )
        if state != "retry pending":
            with self.db:
                self.db.execute("UPDATE delivery SET sent=? WHERE id=1", (last,))
