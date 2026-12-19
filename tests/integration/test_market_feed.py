import json
import struct

import pandas as pd
import pytest

from app import market_feed as feed

START = pd.Timestamp("2030-01-07 09:15", tz=feed.ZONE)
END = START + feed.STEP


def test_no_reserved_period_request():
    def forbidden(*args):
        pytest.fail("A protected request reached transport")

    client = feed.AngelFeed({"A": "1"}, request=forbidden)
    client.jwt = "dummy"
    before = pd.Timestamp("2026-11-13 09:15", tz=feed.ZONE)
    with pytest.raises(feed.FeedError, match="post-reserve"):
        client.candles("A", before, before)


def packet(bid=10000, ask=10005, when=END):
    buf = bytearray(379)
    buf[:6] = b"\x03\x012885"
    struct.pack_into("<q", buf, 35, when.value // 1_000_000)
    struct.pack_into("<Hqq", buf, 147, 1, 20, bid)
    struct.pack_into("<Hqq", buf, 247, 0, 10, ask)
    return bytes(buf)


class Socket:
    def __init__(self):
        self.data = [packet(), packet(when=START)]
        self.sent = []
        self.closed = False

    def send(self, msg):
        self.sent.append(msg)

    def settimeout(self, seconds):
        assert seconds == 1

    def recv(self):
        return self.data.pop(0)

    def close(self):
        self.closed = True


@pytest.fixture
def source(monkeypatch):
    pytest.importorskip("websocket")
    pytest.importorskip("pyotp")
    for key in (
        "LOCAL_IP",
        "PUBLIC_IP",
        "MAC_ADDRESS",
        "API_KEY",
        "CLIENT_ID",
        "PASSWORD",
        "TOTP_SECRET",
    ):
        monkeypatch.setenv("ANGEL_" + key, "A" * 16)
    calls = []

    def request(route, headers, body):
        calls.append(route)
        if route in (feed.LOGIN, feed.RENEW):
            return dict(jwtToken="jwt", feedToken="quote", refreshToken="renew")
        assert route == feed.CANDLES and body["symboltoken"] == "2885"
        return [[START.isoformat(), 100, 102, 99, 101, 1000]]

    obj = feed.AngelFeed({"RELIANCE": "2885"}, request, lambda headers: Socket())
    obj.pump()
    return obj, calls


def test_subscription_and_exact_bar(source):
    obj, calls = source
    assert json.loads(obj.socket.sent[0])["params"] == dict(
        mode=3, tokenList=[dict(exchangeType=1, tokens=["2885"])]
    )
    obj.pump()
    row = obj.completed("RELIANCE", START, lambda: END)
    assert (row["bid"], row["ask"], row["close"], row["volume"]) == (100, 100.05, 101, 1000)
    assert calls == [feed.LOGIN, feed.CANDLES]


@pytest.mark.parametrize("payload", [b"abc", packet(10100), packet(ask=0), packet()[:300]])
def test_bad_data(payload):
    with pytest.raises(feed.FeedError):
        feed.snapshot(payload, {"2885"})


def test_wrong_instrument():
    with pytest.raises(feed.FeedError):
        feed.snapshot(packet(), {"999"})


@pytest.mark.parametrize("age", [-1, 11, 31])
def test_stale_or_incomplete(source, age):
    obj, _ = source
    with pytest.raises(feed.FeedError):
        obj.completed("RELIANCE", START, lambda: END + pd.Timedelta(seconds=age))


def test_reconnect_and_expiry(source):
    obj, calls = source
    old = obj.socket
    old.data = [b""]
    with pytest.raises(feed.FeedError):
        obj.pump()
    assert old.closed and not obj.quotes
    obj.pump()
    assert obj.socket is not old and len(obj.quotes) == 1
    obj.renew_at = 0
    obj.pump()
    assert calls == [feed.LOGIN, feed.RENEW]


def test_fallback_and_redaction(source):
    obj, _ = source

    def fail(*args):
        raise feed.FeedError("sensitive provider details")

    obj.request = fail
    obj.renew_at = 0
    with pytest.raises(feed.FeedError, match="Check the market") as err:
        obj.pump()
    assert "sensitive" not in str(err.value)
    assert obj.jwt is None


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [START.isoformat(), 100, 99, 99, 100, 50],
        [START.isoformat(), 100, 101, 99, float("nan"), 100],
    ],
)
def test_invalid_candle(source, bad):
    obj, _ = source
    obj.request = lambda *args: [bad]
    with pytest.raises(feed.FeedError):
        obj.completed("RELIANCE", START, lambda: END)


def test_block_unknown_path():
    with pytest.raises(ValueError):
        feed.post("/unsupported", {}, {})


def test_expired_rest_session_recovers_with_new_subscription(source):
    obj, calls = source
    original = obj.request

    def expire(*args):
        raise feed.Expired("expired")

    obj.request = expire
    with pytest.raises(feed.Expired):
        obj.completed("RELIANCE", START, lambda: END)
    assert obj.jwt is None and not obj.quotes
    obj.request = original
    obj.pump()
    assert calls == [feed.LOGIN, feed.RENEW]
    assert obj.completed("RELIANCE", START, lambda: END)["bid"] == 100


def test_preclose_quote_rejected(source):
    obj, _ = source
    obj.quotes["2885"] = feed.Quote(END - pd.Timedelta(seconds=1), 100, 100.05)
    with pytest.raises(feed.FeedError):
        obj.completed("RELIANCE", START, lambda: END)
