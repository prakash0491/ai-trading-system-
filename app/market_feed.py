"""Angel One NSE cash market data. Fixed authentication and candle routes only."""

import http.client
import json
import math
import os
import struct
import time
from dataclasses import dataclass

import pandas as pd

from app.forward_rules import FIRST_ALLOWED, MAX_AGE_SECONDS, MAX_QUOTE_SECONDS, STEP

ZONE = "Asia/Kolkata"
LOGIN = "/rest/auth/angelbroking/user/v1/loginByPassword"
RENEW = "/rest/auth/angelbroking/jwt/v1/generateTokens"
CANDLES = "/rest/secure/angelbroking/historical/v1/getCandleData"
STREAM = "wss://smartapisocket.angelone.in/smart-stream"


class FeedError(Exception):
    """Public errors contain no request headers, credentials or response bodies."""


class Expired(FeedError):
    pass


class LoginError(FeedError):
    pass


def post(path, headers, body):
    if path not in (LOGIN, RENEW, CANDLES):
        raise ValueError("Unsupported market data route")
    conn = http.client.HTTPSConnection("apiconnect.angelone.in", timeout=4)
    try:
        conn.request("POST", path, json.dumps(body), headers)
        response = conn.getresponse()
        if response.status in (401, 403):
            raise Expired("Session rejected")
        if response.status != 200:
            raise FeedError("Market data provider unavailable")
        message = json.loads(response.read(2_000_000))
        if message.get("errorcode") in ("AG8001", "AG8002", "AG8003"):
            raise Expired("Token expired")
        if message.get("status") is not True or message.get("data") is None:
            raise FeedError("Request rejected")
        return message["data"]
    except (OSError, http.client.HTTPException, ValueError, AttributeError):
        raise FeedError("Invalid or interrupted response") from None
    finally:
        conn.close()


def connect(headers):
    import websocket

    return websocket.create_connection(STREAM, header=headers, timeout=4, redirect_limit=0)


@dataclass(frozen=True)
class Quote:
    timestamp: pd.Timestamp
    bid: float
    ask: float


def snapshot(packet, tokens):
    if len(packet) != 379 or packet[:2] != bytes((3, 1)):
        raise FeedError("Unexpected NSE snapshot layout")
    try:
        token = packet[2:27].split(b"\0")[0].decode("ascii")
        timestamp = pd.Timestamp(
            struct.unpack_from("<q", packet, 35)[0], unit="ms", tz="UTC"
        ).tz_convert(ZONE)
    except (ValueError, OverflowError):
        raise FeedError("Invalid instrument or exchange timestamp") from None
    if token not in tokens:
        raise FeedError("Unsubscribed instrument")
    sides = {0: [], 1: []}
    for offset in range(147, 347, 20):
        side, quantity, price = struct.unpack_from("<Hqq", packet, offset)
        if side not in sides or min(quantity, price) < 0:
            raise FeedError("Invalid depth")
        if quantity and price:
            sides[side].append(price / 100)
    if not all(sides.values()) or max(sides[1]) > min(sides[0]):
        raise FeedError("Missing or crossed book")
    return token, Quote(timestamp, max(sides[1]), min(sides[0]))


class AngelFeed:
    def __init__(self, instruments, request=post, socket_factory=connect):
        self.instruments = dict(instruments)
        self.tokens = set(instruments.values())
        if (
            not self.tokens
            or len(self.tokens) != len(instruments)
            or not all(isinstance(t, str) and t.isdigit() for t in self.tokens)
        ):
            raise ValueError("Unique NSE instrument tokens required")
        self.request = request
        self.socket_factory = socket_factory
        self.socket = None
        self.quotes = {}
        self.refresh = None
        self.jwt = None
        self.last_call = -math.inf

    def authenticate(self):
        import pyotp

        try:
            self.headers = {
                "Content-Type": "application/json",
                "Accept": "application/json",
                "X-UserType": "USER",
                "X-SourceID": "WEB",
                "X-ClientLocalIP": os.environ["ANGEL_LOCAL_IP"],
                "X-ClientPublicIP": os.environ["ANGEL_PUBLIC_IP"],
                "X-MACAddress": os.environ["ANGEL_MAC_ADDRESS"],
                "X-PrivateKey": os.environ["ANGEL_API_KEY"],
            }
            self.client = os.environ["ANGEL_CLIENT_ID"]
            if self.refresh:
                try:
                    data = self.request(RENEW, self.headers, {"refreshToken": self.refresh})
                except FeedError:
                    self.refresh = None
            if not self.refresh:
                body = dict(
                    clientcode=self.client,
                    password=os.environ["ANGEL_PASSWORD"],
                    totp=pyotp.TOTP(os.environ["ANGEL_TOTP_SECRET"]).now(),
                )
                data = self.request(LOGIN, self.headers, body)
            self.refresh = data.get("refreshToken") or self.refresh
            self.jwt = data["jwtToken"].removeprefix("Bearer ")
            self.feed = data["feedToken"]
            if not (self.jwt and self.feed and self.refresh):
                raise FeedError("Incomplete session")
        except Exception:
            self.refresh = self.jwt = None
            raise LoginError("Check the market data session and environment") from None

    def close(self):
        sock, self.socket = self.socket, None
        self.quotes.clear()
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass

    def open(self):
        self.close()
        if not self.jwt or time.monotonic() >= self.renew_at:
            self.authenticate()
            self.renew_at = time.monotonic() + 6 * 3600
        try:
            self.socket = self.socket_factory(
                {
                    "Authorization": "Bearer " + self.jwt,
                    "x-api-key": self.headers["X-PrivateKey"],
                    "x-client-code": self.client,
                    "x-feed-token": self.feed,
                }
            )
            self.socket.settimeout(1)
            self.socket.send(
                json.dumps(
                    dict(
                        correlationID="paperfeed1",
                        action=1,
                        params=dict(
                            mode=3, tokenList=[dict(exchangeType=1, tokens=sorted(self.tokens))]
                        ),
                    )
                )
            )
            self.last_ping = self.last_received = time.monotonic()
        except Exception:
            self.close()
            self.jwt = None
            raise FeedError("Connection failed") from None

    def pump(self):
        import websocket

        if self.socket is None or time.monotonic() >= self.renew_at:
            self.open()
        try:
            clock = time.monotonic()
            if clock - self.last_received > 20:
                raise FeedError("Feed silent")
            if clock - self.last_ping >= 8:
                self.socket.send("ping")
                self.last_ping = clock
            packet = self.socket.recv()
            if packet in ("pong", b"pong"):
                self.last_received = clock
                return
            if not isinstance(packet, bytes) or not packet:
                raise FeedError("Subscription disconnected")
            token, quote = snapshot(packet, self.tokens)
            if token not in self.quotes or quote.timestamp > self.quotes[token].timestamp:
                self.quotes[token] = quote
            self.last_received = clock
        except (TimeoutError, websocket.WebSocketTimeoutException):
            return
        except Exception:
            self.close()
            raise FeedError("Feed disconnected or invalid packet") from None

    def candles(self, symbol, start, end):
        if (
            start.tz_convert(ZONE).date().isoformat() < FIRST_ALLOWED
            or start > end
            or start.date() != end.date()
        ):
            raise FeedError("Only single post-reserve sessions are supported")
        token = self.instruments[symbol]
        if not self.jwt:
            raise FeedError("Missing market data session")
        body = dict(
            exchange="NSE",
            symboltoken=token,
            interval="FIVE_MINUTE",
            fromdate=start.strftime("%Y-%m-%d %H:%M"),
            todate=(end + STEP).strftime("%Y-%m-%d %H:%M"),
        )
        time.sleep(max(0, 0.55 - (time.monotonic() - self.last_call)))
        self.last_call = time.monotonic()
        try:
            rows = self.request(CANDLES, {**self.headers, "Authorization": "Bearer " + self.jwt}, body)
        except Expired:
            self.close()
            self.jwt = None
            raise
        result = {}
        try:
            for raw in rows:
                stamp = pd.Timestamp(raw[0]).tz_convert(ZONE)
                if not start <= stamp <= end:
                    continue
                values = list(map(float, raw[1:]))
                o, h, low, c, volume = values
                if (
                    stamp in result
                    or stamp.floor("5min") != stamp
                    or not all(map(math.isfinite, values))
                    or volume <= 0
                    or not 0 < low <= min(o, c) <= max(o, c) <= h
                ):
                    raise ValueError()
                result[stamp] = dict(
                    symbol=symbol,
                    timestamp=stamp.isoformat(),
                    open=o,
                    high=h,
                    low=low,
                    close=c,
                    volume=volume,
                )
        except (ValueError, TypeError, IndexError, OverflowError):
            raise FeedError("Malformed or duplicate candle") from None
        return result

    def completed(self, symbol, start, clock):
        cutoff = start + STEP
        if not 0 <= (clock() - cutoff).total_seconds() <= MAX_AGE_SECONDS:
            raise FeedError("Outside capture window")
        row = self.candles(symbol, start, start).get(start)
        quote = self.quotes.get(self.instruments[symbol])
        arrival = clock()
        if (
            row is None
            or quote is None
            or quote.timestamp < cutoff
            or not 0 <= (arrival - quote.timestamp).total_seconds() <= MAX_QUOTE_SECONDS
        ):
            raise FeedError("Missing candle or stale quote")
        if (arrival - cutoff).total_seconds() > MAX_AGE_SECONDS:
            raise FeedError("Late candle")
        return dict(row, bid=quote.bid, ask=quote.ask, quote_time=quote.timestamp.isoformat())
