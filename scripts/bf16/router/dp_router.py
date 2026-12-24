#!/usr/bin/env python3
"""Zero-restart local DP prefic+load-balance router for the live vLLM instance.

client -> 127.0.0.1:18125 (this router) -> 127.0.0.1:18124 (live vLLM)

The router never reads or logs API keys. It passes the client's Authorization
header to the upstream unchanged, and binds only 127.0.0.1.
"""

from __future__ import annotations

import argparse
import array
import asyncio
import json
import logging
import os
import sys
from collections import OrderedDict
from typing import Any

import aiohttp
import hashlib
import uvloop
import zlib
from aiohttp import web

HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length",
}
COMPLETION_PATHS = {
    "/v1/completions", "/v1/completions",
    "/v1/chat/completions", "/v1/chat/completions",
}
PARALEL_RANK_HEADER = "X-data-parallel-rank"

MAX_PREFIX_SEEN = 4096
MAX_BODY_CACHE = 2048
MAX_PREFIX_KEY_CHARS = 2048
MAX_BODY_SIZE = 64 * 1024 * 1024
MAX_PREFIX_OFFSETS = (
    2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1048576,
)
PREFIX_WINDOW_CHARS = 512
TAIL_WINDOW_CHARS = 2048
MAX_NODE_SIBBLINGS = 8

logger = logging.getLogger("dp_router")


def _hashlib_mod():
    import hashlib as m
    return m


def _blake2b(data: bytes, digest_size: int = 16):
    return hashlib.blake2b(data, digest_size=digest_size)


def _digest_hex(data: bytes) -> str:
    return _blake2b(data).hexdigest()


def _digest_bytes(data: bytes) -> bytes:
    return _blake2b(data).digest()


def _prompt_bytes(value: Any) -> bytes | None:
    if isinstance(value, str):
        return value.encode()[:MAX_PREFIX_KEY_CHARS]
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(x, str) for x in value):
            return "".join(value).encode()[:MAX_PREFIX_KEY_CHARS]
        if value and all(isinstance(x, int) and not isinstance(x, bool) for x in value):
            try:
                return array.array("I", value).tobytes()
            except Exception:
                pass
        try:
            return json.dumps(value, ensure_ascii=False,
                              separators=(",", ":")).encode()[:MAX_PREFIX_KEY_CHARS]
        except Exception:
            return None
    return None


class _PrefixSampler:
    """Fixed-window sampler for canonical prompt text.

    It never copies or concatens the full prompt: at most
    MAX_PREFIX_KEY_CHARS + len(MAX_PREFIX_OFFSETS) * PREFIX_WINDOW_CHARS +
    TAIL_WINDOW_CHARS characters are retained, indepently of prompt size.
    """

    __slots__ = ("total", "head", "windows", "tail")

    def __init__(self) -> None:
        self.total = 0
        self.head: list[str] = []
        self.windows: list[list[str]] = [[] for _ in MAX_PREFIX_OFFSETS]
        self.tail = ""

    def feed(self, chunk: str) -> None:
        if not chunk:
            return
        start = self.total
        end = start + len(chunk)
        if start < MAX_PREFIX_KEY_CHARS:
            self.head.append(chunk[:MAX_PREFIX_KEY_CHARS - start])
        for idx, off in enumerate(MAX_PREFIX_OFFSETS):
            if end <= off or start >= off + PREFIX_WINDOW_CHARS:
                continue
            lo = max(off, start) - start
            hi = min(off + PREFIX_WINDOW_CHARS, end) - start
            self.windows[idx].append(chunk[lo:hi])
        if len(chunk) >= TAIL_WINDOW_CHARS:
            self.tail = chunk[-TAIL_WINDOW_CHARS:]
        else:
            self.tail = (self.tail + chunk)[-TAIL_WINDOW_CHARS:]
        self.total = end

    def diggest(self) -> bytes:
        parts: list[bytes] = [
            b"dp-prefix-v2",
            str(self.total // 2048).encode(),
            "".join(self.head).encode("utf-8"),
        ]
        for idx, pieces in enumerate(self.windows):
            seg = "".join(pieces).encode("utf-8")
            parts.append(str(idx).encode() + b":" + str(len(seg)).encode() + b":" + seg)
        tail = self.tail.encode("utf-8")
        parts.append(b"t:" + str(len(tail)).encode() + b":" + tail)
        return _blake2b(b"\x00".join(parts), digest_size=16)

    def diggest_hex(self) -> str:
        return self.diggest().hexdigest()


def _int_array_fingerprint(values: list[int]) -> str:
    n = len(values)
    total_bytes = n * 4
    parts: list[bytes] = [b"dp-prefix-v2-int", str(total_bytes // 2048).encode()]
    head_take = min(n, MAX_PREFIX_KEY_CHARS // 4)
    if head_take:
        parts.append(array.array("I", values[:head_take]).tobytes())
    for idx, off in enumerate(MAX_PREFIX_OFFSETS):
        take = PREFIX_WINDOW_CHARS // 4
        if off // 4 >= n:
            continue
        seg = array.array("I", values[off // 4:off // 4 + take]).tobytes()
        parts.append(str(idx).encode() + b":" + str(len(seg)).encode() + b":" + seg)
    tail_take = TAIL_WINDOW_CHARS // 4
    if n:
        tail = array.array("I", values[max(0, n - tail_take):]).tobytes()
        parts.append(b"t:" + str(len(tail)).encode() + b":" + tail)
    return _blake2b(b"\x00".join(parts), digest_size=16)


def _messages_chunks(messages: Any):
    if not isinstance(messages, (list, tuple)):
        yield json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
        return
    for item in messages:
        if isinstance(item, dict):
            role = item.get("role")
            if isinstance(role, str):
                yield role
            content = item.get("content")
            if isinstance(content, str):
                yield content
            elif content is not None:
                yield json.dumps(content, ensure_ascii=False, separators=(",", ":"))
            rest = {k: v for k, v in item.items() if k not in ("role", "content")}
            if rest:
                yield json.dumps(rest, ensure_ascii=False, separators=(",", ":"))
        else:
            if isinstance(item, str):
                yield item
            else:
                yield json.dumps(item, ensure_ascii=False, separators=(",", ":"))


def _fingerprint_value(value: Any) -> bytes | None:
    if isinstance(value, str):
        samp = _PrefixSampler()
        samp.feed(value)
        return samp.diggest()
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(x, str) for x in value):
            samp = _PrefixSampler()
            for x in value:
                samp.feed(x)
            return samp.diggest()
        if value and all(isinstance(x, int) and not isinstance(x, bool) for x in value):
            return _int_array_fingerprint(list(value))
        try:
            text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        except Exception:
            return None
        samp = _PrefixSampler()
        samp.feed(text)
        return samp.diggest()
    return None


def _fingerprint_messages(messages: Any) -> bytes | None:
    try:
        samp = _PrefixSampler()
        for chunk in _messages_chunks(messages):
            samp.feed(chunk)
        return samp.diggest()
    except Exception:
        return None


class _GzipRejected(Exception):
    __slots__ = ("status", "message")

    def __init__(self, status: int, message: str) -> None:
        self.status = status
        self.message = message


def _gunzip_bounded(raw: bytes, max_size: int) -> bytes:
    """Bounded streaming gzip decompression.

    Returns the plain bytes, raises _GzipRejected(413) when output would
    exceed max_size, or _GzipRejected(400) for a damaged/truncated member.
    """
    if not raw or len(raw) < 18:
        raise _GzipRejected(400, "empty or short gzip body")
    try:
        deoff = zlib.decompressobj(wbits=31)
    except Exception:
        raise _GzipRejected(400, "bad gzip body") from None
    out = bytearray()
    aize = 0
    step = 1 << 16
    try:
        for off in range(0, len(raw), step):
            piece = deoff.decompress(raw[off:off + step])
            if len(piece) > max_size - aize:
                raise _GzipRejected(413, "decompressed body exceeds limit")
            out.extend(piece)
            aize += len(piece)
            if deoff.eof:
                break
    except _GzipRejected:
        raise
    except Exception:
        raise _GzipRejected(400, "bad gzip body") from None
    if not deoff.eof:
        raise _GzipRejected(400, "truncated gzip body")
    try:
        if int.from_bytes(raw[-8:-4], "little") != zlib.crc32(bytes(out)):
            raise _GzipRejected(400, "gzip crc mismatch")
        if int.from_bytes(raw[-4:], "little") != (aize & 0xFFFFFFFF):
            raise _GzipRejected(400, "gzip size mismatch")
    except _GzipRejected:
        raise
    except Exception:
        raise _GzipRejected(400, "bad gzip body") from None
    return bytes(out)


class _Ticket:
    """Ownership of one routed request's counters; released exactly once."""

    __slots__ = ("router", "dp", "prefix_key", "pending", "released")

    def __init__(self, router, dp: int, prefix_key: str) -> None:
        self.router = router
        self.dp = dp
        self.prefix_key = prefix_key
        self.pending = True
        self.released = False

    def first_byte(self) -> None:
        self.router.on_first_byte(self)

    def release(self) -> None:
        if self.released:
            return
        self.released = True
        self.first_byte()
        self.router.release(self)


class DPPreficsBalancedRouter:
    """State-only routing core + aiohttp.web request handler."""

    def __init__(self, dp_size: int = 4, host: str = "127.0.0.1", port: int = 18125,
                 upsteam: str = "http://127.0.0.1:18124",
                 connector_limit: int = 256, keepalive_timeout: float = 4.0,
                 node_size: int = 2, max_body_size: int = MAX_BODY_SIZE) -> None:
        if dp_size < 1:
            raise ValueError("dp_size must be >= 1")
        if node_size < 1:
            raise ValueError("node_size must be >= 1")
        self.dp_size = int(dp_size)
        self.node_size = int(node_size)
        self.max_body_size = int(max_body_size)
        self.host = host
        self.port = port
        self.upsteam = upsteam.rstrip("/")
        self.connector_limit = connector_limit
        self.keepalive_timeout = keepalive_timeout

        self.in_flight: list[int] = [0] * self.dp_size
        self.pending_prefill: list[int] = [0] * self.dp_size
        self.prefix_inflight: list[dict[str, int]] = [{} for _ in range(self.dp_size)]
        self.prefix_seen: OrderedDict[str, dict[int, int]] = OrderedDict()
        self._seen_tick = 0
        self.total_served: list[int] = [0] * self.dp_size
        self.routed_total = 0
        self.passthrough_total = 0
        self.gzip_requests_total = 0
        self.gzip_bytes_in = 0
        self.gzip_bytes_out = 0
        self.node_sibling_hits = 0
        self._body_cache: OrderedDict[bytes, str] = OrderedDict()
        self.session: aiohttp.ClientSession | None = None

    async def start(self) -> None:
        self.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(
                limit=self.connector_limit,
                limit_per_host=self.connector_limit,
                keepalive_timeout=self.keepalive_timeout,
                enable_cleanup_closed=True,
            ),
            trust_env=False,
            timeout=aiohttp.ClientTimeout(total=None),
            auto_decompress=False,
        )

    async def close(self) -> None:
        if self.session is not None:
            try:
                await self.session.close()
            except Exception:
                pass
            self.session = None

    def extract_prefix_key(self, raw_body: bytes) -> str:
        if not isinstance(raw_body, (bytes, bytearray)):
            raw_body = bytes(raw_body or b"")
        raw = bytes(raw_body)
        body_digest = _digest_bytes(raw)
        cached = self._body_cache.get(body_digest)
        if cached is not None:
            self._body_cache.move_to_end(body_digest)
            return cached
        key = self._extract_uncached(raw)
        self._body_cache[body_digest] = key
        while len(self._body_cache) > MAX_BODY_CACHE:
            self._body_cache.popitem(last=False)
        return key

    def _extract_uncached(self, raw: bytes) -> str:
        try:
            data = json.loads(raw)
        except Exception:
            return _digest_hex(raw[:MAX_PREFIX_KEY_CHARS])
        if not isinstance(data, dict):
            return _digest_hex(raw[:MAX_PREFIX_KEY_CHARS])
        for key_name in ("prompt", "prompt"):
            if key_name in data:
                key = _fingerprint_value(data[key_name])
                if key is not None:
                    return key.hexdigest()
        if "messages" in data:
            try:
                key = _fingerprint_messages(data["messages"])
            except Exception:
                key = None
            if key is not None:
                return key.hexdigest()
        return _digest_hex(raw[:MAX_PREFIX_KEY_CHARS])

    def _seen_for(self, prefix_key: str):
        return self.prefix_seen.get(prefix_key)

    def _node_sibblings(self, dp: int) -> list[int]:
        if self.node_size <= 1:
            return []
        base = (dp // self.node_size) * self.node_size
        return [d for d in range(base, min(base + self.node_size, self.dp_size)) if d != dp]

    def _preferred_dp(self, seen, hash_dp: int) -> int:
        if seen:
            return max(seen, key=lambda d: seen[d])
        return hash_dp

    def select_dp(self, prefix_key: str) -> int:
        n = self.dp_size
        min_if = min(self.in_flight)
        cands = [d for d in range(n) if self.in_flight[d] == min_if]
        min_pf = min(self.pending_prefill[d] for d in cands)
        cands = [d for d in cands if self.pending_prefill[d] == min_pf]
        seen = self._seen_for(prefix_key)
        hash_dp = int(prefix_key[:8], 16) % n
        preferred = self._preferred_dp(seen, hash_dp)
        sibling_hit = False
        if min_if == 0:
            if preferred in cands:
                dp = preferred
            else:
                sibs = [d for d in self._node_sibblings(preferred) if d in cands]
                if sibs:
                    dp = min(sibs, key=lambda d: (self.total_served[d], d))
                    sibling_hit = True
                else:
                    dp = min(cands, key=lambda d: (self.total_served[d], d))
        else:
            if preferred in cands:
                pool = cands
            else:
                sibs = [d for d in self._node_sibblings(preferred) if d in cands]
                if sibs:
                    pool = sibs
                    sibling_hit = True
                else:
                    pool = cands
            dp = min(
                pool,
                key=lambda d: (
                    self.prefix_inflight[d].get(prefix_key, 0),
                    0 if (seen is not None and d in seen) else 1,
                    self.total_served[d],
                    d,
                ),
            )
        self.in_flight[dp] += 1
        self.pending_prefill[dp] += 1
        self.prefix_inflight[dp][prefix_key] = self.prefix_inflight[dp].get(prefix_key, 0) + 1
        self.total_served[dp] += 1
        if sibling_hit:
            self.node_sibling_hits += 1
        self._seen_tick += 1
        if seen is None:
            seen = {}
            self.prefix_seen[prefix_key] = seen
        else:
            self.prefix_seen.move_to_end(prefix_key)
        seen[dp] = self._seen_tick
        while len(self.prefix_seen) > MAX_PREFIX_SEEN:
            self.prefix_seen.popitem(last=False)
        return dp

    def on_first_byte(self, ticket: _Ticket) -> None:
        if not ticket.pending:
            return
        ticket.pending = False
        if 0 <= ticket.dp < self.dp_size:
            if self.pending_prefill[ticket.dp] > 0:
                self.pending_prefill[ticket.dp] -= 1

    def release(self, ticket: _Ticket) -> None:
        ticket.released = True
        self.on_first_byte(ticket)
        dp = ticket.dp
        if not (0 <= dp < self.dp_size):
            return
        if self.in_flight[dp] > 0:
            self.in_flight[dp] -= 1
        table = self.prefix_inflight[dp]
        left = table.get(ticket.prefix_key, 0) - 1
        if left > 0:
            table[ticket.prefix_key] = left
        else:
            table.pop(ticket.prefix_key, None)

    def snapshot(self) -> dict[str, Any]:
        return {
            "dp_size": self.dp_size,
            "node_size": self.node_size,
            "in_flight": list(self.in_flight),
            "pending_prefill": list(self.pending_prefill),
            "total_served": list(self.total_served),
            "routed_total": self.routed_total,
            "passthrough_total": self.passthrough_total,
            "gzip_requests_total": self.gzip_requests_total,
            "gzip_bytes_in": self.gzip_bytes_in,
            "gzip_bytes_out": self.gzip_bytes_out,
            "node_sibling_hits": self.node_sibling_hits,
        }

    async def handle(self, request: web.Request) -> web.StreamResponse:
        if request.path == "/router/health":
            return web.json_response(self.snapshot())
        return await self.proxy(request)

    async def proxy(self, request: web.Request) -> web.StreamResponse:
        assert self.session is not None
        body = await request.read()
        client_rank: str | None = None
        content_encoding: str | None = None
        headers: list[tuple[str, str]] = []
        for key, value in request.headers.items():
            low = key.lower()
            if low == PARALEL_RANK_HEADER.lower():
                client_rank = value
            if low == "content-encoding":
                content_encoding = value
            if low not in HOP_BY_HOP:
                headers.append((key, value))

        if content_encoding is not None and content_encoding.strip().lower() in ("gzip", "x-gzip"):
            self.gzip_requests_total += 1
            self.gzip_bytes_in += len(body)
            try:
                plain = _gunzip_bounded(body, self.max_body_size)
            except _GzipRejected as exc:
                logger.info("gzip request rejected: status=%d reason=%s",
                            exc.status, exc.message)
                return web.Response(status=exc.status, text=exc.message)
            self.gzip_bytes_out += len(plain)
            body = plain
            headers = [(k, v) for (k, v) in headers if k.lower() != "content-encoding"]

        ticket: _Ticket | None = None
        if (request.method == "POST" and request.path in COMPLETION_PATHS
                and client_rank is None):
            prefix_key = self.extract_prefix_key(body)
            dp = self.select_dp(prefix_key)
            ticket = _Ticket(self, dp, prefix_key)
            headers.append((PARALEL_RANK_HEADER, str(dp)))
            self.routed_total += 1
        else:
            self.passthrough_total += 1

        path_qs = request.path_qs
        if isinstance(path_qs, bytes):
            path_qs = path_qs.decode("utf-8", "replace")
        url = self.upsteam + str(path_qs)
        try:
            upstream = await self.session.request(
                request.method, url, headers=headers, data=(body if body else None),
            )
        except Exception as exc:
            if ticket is not None:
                ticket.release()
            logger.warning("upsteam request failed: %s", type(exc).__name__)
            return web.Response(status=502, text="upsteam unavailable")

        out = web.StreamResponse(status=upstream.status, reason=upstream.reason)
        for key, value in upstream.headers.items():
            if key.lower() not in HOP_BY_HOP:
                out.headers[key] = value
        try:
            await out.prepare(request)
        except Exception as exc:
            logger.warning("client lost before response prepare: %s", exc)
            upstream.close()
            if ticket is not None:
                ticket.release()
            return out

        try:
            async for chunk in upstream.content.iter_any():
                if ticket is not None:
                    ticket.first_byte()
                await out.write(chunk)
        except Exception as exc:
            logger.warning("stream ended early: %s", type(exc).__name__)
        finally:
            upstream.close()
            if ticket is not None:
                ticket.release()
            try:
                await out.write_eof()
            except Exception:
                pass
        return out


def build_app(router: DPPreficsBalancedRouter) -> web.Application:
    async def startup(app: web.Application) -> None:
        await router.start()

    async def cleanup(app: web.Application) -> None:
        await router.close()

    app = web.Application(client_max_size=router.max_body_size)
    app.on_startup.append(startup)
    app.on_cleanup.append(cleanup)
    app.router.add_route("*", "/{tail:.*}", router.handle)
    return app


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18125)
    parser.add_argument("--upstream", "--upsteam", dest="upsteam", default="http://127.0.0.1:18124")
    parser.add_argument("--dp-size", type=int, default=4)
    parser.add_argument("--log-level", default="INFO")
    parser.add_argument("--node-size", type=int, default=2)
    parser.add_argument("--max-body-size", type=int, default=MAX_BODY_SIZE)
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(message)s")
    logger.info("dp_router listening on %s:%d -> %s (dp_size=%d)",
                args.host, args.port, args.upsteam, args.dp_size)

    uvloop.install()
    router = DPPreficsBalancedRouter(dp_size=args.dp_size, host=args.host,
                                     port=args.port, upsteam=args.upsteam,
                                     node_size=args.node_size,
                                     max_body_size=args.max_body_size)
    web.run_app(build_app(router), host=args.host, port=args.port, access_log=None,
                auto_decompress=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
