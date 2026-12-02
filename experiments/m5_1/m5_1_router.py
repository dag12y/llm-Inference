"""HTTP streaming proxy for two local OpenAI-compatible replicas (round-robin or least-inflight)."""
import asyncio
import itertools
import json
import os

import httpx

UPSTREAMS = ("http://127.0.0.1:8001", "http://127.0.0.1:8002")
HOP_HEADERS = {
    b"connection", b"keep-alive", b"proxy-authenticate", b"proxy-authorization",
    b"te", b"trailer", b"transfer-encoding", b"upgrade", b"proxy-connection",
}


def end_to_end(headers, *, outgoing_request=False):
    blocked = HOP_HEADERS | ({b"host"} if outgoing_request else set())
    for key, value in headers:
        if key.lower() == b"connection":
            blocked.update(part.strip().lower() for part in value.split(b","))
    return [(key, value) for key, value in headers if key.lower() not in blocked]


async def json_response(send, status, value):
    body = json.dumps(value).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": body})


class Router:
    def __init__(self, upstreams=None):
        if upstreams is None:
            raw = os.getenv("M5_1_UPSTREAMS", "")
            upstreams = tuple(u.strip() for u in raw.split(",") if u.strip()) if raw else UPSTREAMS
        self.upstreams = upstreams
        self.routes = itertools.cycle(range(len(upstreams)))
        self.counts = [0] * len(upstreams)
        self.active = [0] * len(upstreams)
        route_mode = os.getenv("M5_1_ROUTE") or os.getenv("M5_ROUTE") or "round_robin"
        self.least_inflight = route_mode == "least_inflight"
        self.client = None

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            await receive()
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(3600.0, connect=5),
                limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
                trust_env=False,
            ) as self.client:
                await send({"type": "lifespan.startup.complete"})
                await receive()
            await send({"type": "lifespan.shutdown.complete"})
            return

        method, path = scope["method"], scope["path"]
        if method == "GET" and path == "/health":
            await json_response(send, 200, {"status": "ok", "upstreams": len(self.upstreams)})
            return
        if method == "GET" and path in ("/_m4/routes", "/_m5_1/routes"):
            await json_response(send, 200, dict(zip(self.upstreams, self.counts)))
            return

        # OpenAI requests carry JSON. Buffer the request body and relay the response incrementally.
        body = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            body.extend(event.get("body", b""))
            if not event.get("more_body", False):
                break

        replica = 0
        if method == "POST":
            replica = next(self.routes)
            if self.least_inflight:
                replica = min(range(len(self.upstreams)), key=lambda i: (self.active[i], i != replica))
            self.counts[replica] += 1
        target = httpx.URL(self.upstreams[replica]).copy_with(
            raw_path=scope.get("raw_path", path.encode()) +
            (b"?" + scope["query_string"] if scope["query_string"] else b"")
        )
        request = self.client.build_request(
            method, target, content=bytes(body), headers=end_to_end(scope["headers"], outgoing_request=True)
        )
        relay = asyncio.create_task(self.relay(request, send))
        disconnect = asyncio.create_task(self.wait_disconnect(receive))
        if method == "POST" and self.least_inflight:
            self.active[replica] += 1
        try:
            done, _ = await asyncio.wait((relay, disconnect), return_when=asyncio.FIRST_COMPLETED)
            if relay in done:
                await relay
        finally:
            relay.cancel()
            disconnect.cancel()
            if method == "POST" and self.least_inflight:
                self.active[replica] -= 1
            await asyncio.gather(relay, disconnect, return_exceptions=True)

    async def relay(self, request, send):
        try:
            response = await self.client.send(request, stream=True)
        except httpx.RequestError:
            await json_response(send, 502, {"error": {"message": "Replica unavailable",
                                                      "type": "upstream_error"}})
            return
        try:
            await send({"type": "http.response.start", "status": response.status_code,
                        "headers": end_to_end(response.headers.raw)})
            async for chunk in response.aiter_raw():
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
            await send({"type": "http.response.body", "body": b""})
        finally:
            await response.aclose()

    @staticmethod
    async def wait_disconnect(receive):
        while (await receive())["type"] != "http.disconnect":
            pass


app = Router()
