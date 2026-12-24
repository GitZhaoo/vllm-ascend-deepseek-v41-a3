#!/usr/bin/env python3
"""Unit + end-to-end tests for scripts/bf16/router/dp_router.py.

Run:
    source ./env.sh && python3.12 -B -m unittest -v tests/test_dp_router.py 2>&1
"""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import socket
import subprocess
import sys
import time
import unittest
from collections import Counter
from pathlib import Path

import aiohttp
from aiohttp import web

_HERE = Path(__file__).resolve().parents[1] / "scripts" / "bf16" / "router"
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import dp_router
from dp_router import DPPreficsBalancedRouter, _Ticket

GOOD_KEY = "Bearer test-key-1234"
BAD_KEY = "Bearer wrong-key"


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])
    finally:
        s.close()


def _wait_tcp(port: int, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(0.2)
        try:
            s.connect(("127.0.0.1", port))
            return
        except OSError:
            time.sleep(0.05)
        finally:
            s.close()
    raise RuntimeError(f"port 127.0.0.1:{port} did not open")


def _new_router(dp_size: int = 4) -> DPPreficsBalancedRouter:
    return DPPreficsBalancedRouter(dp_size=dp_size, host="127.0.0.1",
                                   port=18125, upsteam="http://127.0.0.1:18124")


def _body(prompt: str) -> bytes:
    return json.dumps({"model": "test-model", "prompt": prompt, "max_tokens": 8,
                       "stream": True}).encode()




async def _one_select(r, key):
    return r.select_dp(key)


async def _gather_select(r, keys):
    return await asyncio.gather(*(_one_select(r, k) for k in keys))


class RouterCoreTest(unittest.TestCase):
    def test_01_extract_prefix_key_cache_and_variants(self) -> None:
        r = _new_router()
        body_a = _body("ALPHA prefix body")
        body_b = json.dumps({"prompt": "ALPHA prefix body"}).encode()
        key_a = r.extract_prefix_key(body_a)
        key_a2 = r.extract_prefix_key(body_a)
        self.assertEqual(key_a, key_a2)
        self.assertEqual(len(r._body_cache), 1)   # second call hot-hit the cache
        key_b = r.extract_prefix_key(body_b)
        self.assertEqual(key_a, key_b)            # str prompt canonicalizes identically
        key_c = r.extract_prefix_key(_body("BETA prefix body"))
        self.assertNotEqual(key_a, key_c)
        # list[str], list[int] and messages are supported / bounded
        k1 = r.extract_prefix_key(json.dumps({"prompt": ["a", "b", "c"]}).encode())
        k2 = r.extract_prefix_key(json.dumps({"prompt": [11, 22, 33]}).encode())
        k3 = r.extract_prefix_key(json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode())
        self.assertEqual(len({k1, k2, k3}), 3)
        # invalid JSON falls back to hashing raw bytes (no exception)
        k_bad = r.extract_prefix_key(b"{not-json")
        self.assertEqual(len(k_bad), 32)
        self.assertTrue(len(r._body_cache) <= dp_router.MAX_BODY_CACHE)

    def test_02_single_stream_stickiness_100pct(self) -> None:
        r = _new_router()
        body = _body("single stream prefix A")
        picks = []
        for _ in range(10):
            key = r.extract_prefix_key(body)
            dp = r.select_dp(key)
            ticket = _Ticket(r, dp, key)
            ticket.first_byte()
            ticket.release()
            picks.append(dp)
            self.assertEqual(r.in_flight, [0, 0, 0, 0])
            self.assertEqual(r.pending_prefill, [0, 0, 0, 0])
        self.assertEqual(len(set(picks)), 1, f"single stream did not stay sticky: {picks}")
        self.assertTrue(0 <= picks[0] < 4)

    def test_03_c4_balanced_1_1_1_1(self) -> None:
        r = _new_router()
        seq = [_body("ALPHA unique workload block"), _body("BETA unique workload block"),
               _body("ALPHA unique workload block"), _body("BETA unique workload block")]

        async def wave():
            keys = [r.extract_prefix_key(b) for b in seq]
            return await _gather_select(r, keys)

        picks = asyncio.run(wave())
        per_dp = Counter(picks)
        self.assertEqual([per_dp[d] for d in range(4)], [1, 1, 1, 1], f"c4 picks={picks}")
        self.assertEqual(r.in_flight, [1, 1, 1, 1])
        self.assertEqual(sum(r.total_served), 4)
        # cleanup and assert zero
        keys = [r.extract_prefix_key(b) for b in seq]
        for _ in range(4):
            ticket = _Ticket(r, picks[_], keys[_])
            ticket.release()
        self.assertEqual(r.in_flight, [0, 0, 0, 0])
        self.assertEqual(r.pending_prefill, [0, 0, 0, 0])
        self.assertTrue(all(not t for t in r.prefix_inflight))

    def test_04_c64_8A_8B_each_dp_16_total(self) -> None:
        for order in ("alt", "seq", "shuffle"):
            r = _new_router()
            raw = ["ALPHA unique c64 block"] * 32 + ["BETA unique c64 block"] * 32
            if order == "alt":
                seq = [raw[i // 2] if i % 2 == 0 else raw[32 + i // 2] for i in range(64)]
            elif order == "seq":
                seq = raw
            else:
                seq = list(raw)
                for i in range(0, 64, 2):
                    seq[i], seq[i + 1] = seq[i + 1], seq[i]
                seq = seq[16:] + seq[:16]
            bodies = [_body(p) for p in seq]
            keys = [r.extract_prefix_key(b) for b in bodies]
            labels = ["A" if p.startswith("ALPHA") else "B" for p in seq]

            async def wave():
                return await _gather_select(r, keys)

            picks = asyncio.run(wave())
            a = [0, 0, 0, 0]
            b = [0, 0, 0, 0]
            for i, dp in enumerate(picks):
                if labels[i] == "A":
                    a[dp] += 1
                else:
                    b[dp] += 1
            self.assertEqual(a, [8, 8, 8, 8], f"{order}: A per-DP {a} picks={picks}")
            self.assertEqual(b, [8, 8, 8, 8], f"{order}: B per-DP {b} picks={picks}")
            self.assertEqual(r.total_served, [16, 16, 16, 16], f"{order}: {r.total_served}")
            self.assertEqual(r.in_flight, [16, 16, 16, 16])
            for i, dp in enumerate(picks):
                ticket = _Ticket(r, dp, keys[i])
                ticket.release()
            self.assertEqual(r.in_flight, [0, 0, 0, 0])
            self.assertEqual(r.pending_prefill, [0, 0, 0, 0])
            self.assertTrue(all(not t for t in r.prefix_inflight),
                            f"{order}: leaved prefix_inflight {r.prefix_inflight}")

    def test_05_release_idempotent_and_error_zero(self) -> None:
        r = _new_router()
        keys = [r.extract_prefix_key(_body(f"prefix-{i}")) for i in range(6)]
        tickets = []
        for k in keys:
            tickets.append(_Ticket(r, r.select_dp(k), k))
        # abnormal path: some release early, some first_byte then release, some release twice
        tickets[0].release()
        tickets[0].release()                      # idempotent
        tickets[1].first_byte()
        tickets[1].first_byte()                   # idempotent
        tickets[1].release()
        tickets[2].first_byte()
        tickets[2].release()
        tickets[3].release()
        tickets[4].first_byte()
        tickets[4].release()
        tickets[5].release()
        self.assertEqual(r.in_flight, [0, 0, 0, 0])
        self.assertEqual(r.pending_prefill, [0, 0, 0, 0])
        self.assertTrue(all(not t for t in r.prefix_inflight))
        # repeated extra releases must never drive counters negative
        tickets[0].release()
        self.assertEqual(r.in_flight, [0, 0, 0, 0])
        self.assertEqual(r.pending_prefill, [0, 0, 0, 0])
        self.assertEqual(min(r.in_flight), 0)
        self.assertEqual(min(r.pending_prefill), 0)
        self.assertEqual(sum(r.total_served), 6)

    def test_06_client_rank_header_passthrough(self) -> None:
        r = _new_router()
        raw = _body("client already routed")
        key = r.extract_prefix_key(raw)
        self.assertEqual(r.in_flight, [0, 0, 0, 0])
        dp = r.select_dp(key)
        self.assertEqual(dp, int(key[:8], 16) % 4)
        self.assertEqual(r.in_flight, [1 if d == dp else 0 for d in range(4)])
        hdrs = {"x-data-parallel-rank": "2", "Authorization": "Bearer x"}
        found = None
        for k, v in hdrs.items():
            if k.lower() == dp_router.PARALEL_RANK_HEADER.lower():
                found = v
        self.assertEqual(found, "2")

    def test_08_multipoint_prefix_fingerprint(self) -> None:
        r = _new_router()
        head = "S" * 3000
        key_a = r.extract_prefix_key(_body(head + "ALPHA" * 1000))
        key_b = r.extract_prefix_key(_body(head + "BETA" * 1200))
        self.assertNotEqual(key_a, key_b,
                            "same first 2048 chars but different docs must split")
        self.assertEqual(len(key_a), 32)
        # identical long prompt is deterministic and stays on one key
        long_prompt = "L" * 300_000 + "tail-A"
        long_a = r.extract_prefix_key(_body(long_prompt))
        long_b = r.extract_prefix_key(_body(long_prompt))
        self.assertEqual(long_a, long_b)
        # a mutation deep into a >262144-char prompt is still observed
        long_c = r.extract_prefix_key(_body("L" * 300_000 + "tail-B"))
        self.assertNotEqual(long_a, long_c)
        # canonical dict key order and whitespace differences do not matter
        alt = json.dumps({"model": "other", "prompt": long_prompt}).encode()
        self.assertEqual(r.extract_prefix_key(alt), long_a)
        # the sampler never retains more than a fixed number of characters
        big = "Z" * 1_000_000
        samp = dp_router._PrefixSampler()
        samp.feed(big)
        held = len("".join(samp.head)) + sum(
            len("".join(parts)) for parts in samp.windows) + len(samp.tail)
        self.assertLessEqual(held, 40_000)

    def test_09_node_sibling_memcache_affinity(self) -> None:
        r = _new_router()
        key = "00" * 16
        # Sticky preference is DP0, which is currently above min load.
        # Candis are DP1 (same node sibling) and DP2 (other node). DP2 has
        # less total_served, but the node-local sibling must win.
        r.in_flight = [1, 0, 0, 1]
        r.pending_prefill = [1, 0, 0, 1]
        r.total_served = [5, 5, 1, 5]
        r.prefix_seen[key] = {0: 7}
        dp = r.select_dp(key)
        self.assertEqual(dp, 1, f"expected node sibling DP1, got {dp}")
        self.assertEqual(r.node_sibling_hits, 1)
        self.assertEqual(r.in_flight, [1, 1, 0, 1])
        # Fallback: neither preferred nor its sibling is at min load; choose
        # least total_served among all min-load candidates.
        r2 = _new_router()
        r2.in_flight = [0, 0, 1, 1]
        r2.pending_prefill = [0, 0, 1, 1]
        r2.total_served = [5, 1, 9, 9]
        r2.prefix_seen[key] = {2: 3}
        dp2 = r2.select_dp(key)
        self.assertEqual(dp2, 1)
        self.assertEqual(r2.node_sibling_hits, 0)
        self.assertEqual(r2.in_flight, [0, 1, 1, 1])

    def test_10_node_affinity_keeps_c64_balance(self) -> None:
        for order in ("alt", "seq"):
            r = _new_router()
            raw = ["ALPHA unique c64 node block"] * 32 + ["BETA unique c64 node block"] * 32
            if order == "alt":
                seq = [raw[i // 2] if i % 2 == 0 else raw[32 + i // 2] for i in range(64)]
            else:
                seq = raw
            keys = [r.extract_prefix_key(_body(p)) for p in seq]
            picks = [r.select_dp(k) for k in keys]
            self.assertEqual(r.total_served, [16, 16, 16, 16], f"{order}: {r.total_served}")
            for tag in ("ALPHA", "BETA"):
                per = [0, 0, 0, 0]
                for p, dp in zip(seq, picks):
                    if p.startswith(tag):
                        per[dp] += 1
                self.assertEqual(per, [8, 8, 8, 8], f"{order} {tag}: {per}")


def _mock_app(records: list[dict]) -> web.Application:
    async def handler(request: web.Request):
        if request.path == "/health":
            return web.Response(status=200, text="ok")
        if request.path == "/mock/records":
            return web.json_response(records)
        body = await request.read()
        rec = {"method": request.method, "path": request.path,
               "rank": request.headers.get("X-data-parallel-rank"),
               "auth_present": bool(request.headers.get("Authorization")),
               "content_encoding": request.headers.get("Content-Encoding"),
               "body_is_json": body[:1] == b"{" and body[-1:] == b"}",
               "body_len": len(body)}
        records.append(rec)
        auth = request.headers.get("Authorization") or ""
        if auth != GOOD_KEY:
            return web.Response(status=401, text="unauthorized")
        out = web.StreamResponse(status=200)
        out.headers["Content-Type"] = "text/event-stream"
        await out.prepare(request)
        await out.write(b'data: {"chunk": 1}\n\n')
        await asyncio.sleep(0.02)
        await out.write(b'data: {"chunk": 2}\n\n')
        await asyncio.sleep(0.02)
        await out.write(b"data: [DONE]\n\n")
        await out.write_eof()
        return out

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    return app


def _run_mock(port: int) -> int:
    records: list[dict] = []
    app = _mock_app(records)
    web.run_app(app, host="127.0.0.1", port=port, access_log=None,
                handle_signals=False, print=None)
    return 0


class EndToEndTest(unittest.TestCase):
    def test_07_e2e_mock_upstream_sse_auth_health(self) -> None:
        mock_port = _free_port()
        router_port = _free_port()
        while router_port == mock_port:
            router_port = _free_port()
        logdir = Path("/tmp/dp-router-test")
        logdir.mkdir(mode=0o700, exist_ok=True)
        mock_log = logdir / f"mock-{mock_port}.log"
        router_log = logdir / f"router-{router_port}.log"

        mock_proc = None
        router_proc = None
        try:
            with mock_log.open("wb") as mf:
                mock_proc = subprocess.Popen(
                    [sys.executable, "-B", __file__, "--mock-upstream", str(mock_port)],
                    stdout=mf, stderr=mf, stdin=None, close_fds=True)
            with router_log.open("wb") as rf:
                router_proc = subprocess.Popen(
                    [sys.executable, "-B", str(_HERE / "dp_router.py"),
                     "--host", "127.0.0.1", "--port", str(router_port),
                     "--upsteam", f"http://127.0.0.1:{mock_port}", "--dp-size", "4"],
                    stdout=rf, stderr=rf, stdin=None, close_fds=True)
            _wait_tcp(mock_port)
            _wait_tcp(router_port)
            base = f"http://127.0.0.1:{router_port}"

            async def client():
                out = {}
                async with aiohttp.ClientSession(trust_env=False, timeout=aiohttp.ClientTimeout(total=30)) as s:
                    # 1. router health
                    async with s.get(base + "/router/health") as resp:
                        self.assertEqual(resp.status, 200)
                        out["health0"] = json.loads(await resp.text())
                    # 2. router passthrough: /health on upsteam
                    async with s.get(base + "/health") as resp:
                        self.assertEqual(resp.status, 200)
                        out["health_body"] = await resp.text()
                    # 3. missing key -> 401 transparently forwarded
                    async with s.post(base + "/v1/completions",
                                      json={"model": "m", "prompt": "hi"}) as resp:
                        out["noauth_status"] = resp.status
                        out["noauth_body"] = await resp.text()
                    # 4. good key, no rank header -> INJECTED rank, SSE chunks intact
                    async with s.post(base + "/v1/completions",
                                      headers={"Authorization": GOOD_KEY},
                                      json={"model": "m", "prompt": "ALPHA prefics",
                                            "stream": True}) as resp:
                        out["ok_status"] = resp.status
                        out["ok_ct"] = resp.headers.get("Content-Type", "")
                        out["ok_text"] = await resp.text()
                    # 5. good key, client header already present -> passed through unchanged
                    async with s.post(base + "/v1/completions",
                                      headers={"Authorization": GOOD_KEY,
                                               "X-data-parallel-rank": "2"},
                                      json={"model": "m", "prompt": "ALPHA prefics",
                                            "stream": True}) as resp:
                        out["pass_status"] = resp.status
                        out["pass_text"] = await resp.text()
                    # 6. chat route also routed
                    async with s.post(base + "/v1/chat/completions",
                                      headers={"Authorization": GOOD_KEY},
                                      json={"model": "m", "messages": [
                                          {"role": "user", "content": "hello"}]}) as resp:
                        out["chat_status"] = resp.status
                        out["chat_text"] = await resp.text()
                    # 7. mock records through the router (non-completion transparent path)
                    async with s.get(base + "/mock/records") as resp:
                        self.assertEqual(resp.status, 200)
                        out["records"] = json.loads(await resp.text())
                    # 8. final router health
                    async with s.get(base + "/router/health") as resp:
                        self.assertEqual(resp.status, 200)
                        out["health1"] = json.loads(await resp.text())
                    async with s.get(f"http://127.0.0.1:{mock_port}/health") as resp:
                        out["mock_health"] = resp.status
                return out

            out = asyncio.run(client())
            h0 = out["health0"]
            self.assertEqual(h0["dp_size"], 4)
            self.assertEqual(h0["in_flight"], [0, 0, 0, 0])
            self.assertEqual(out["health_body"], "ok")
            self.assertEqual(out["noauth_status"], 401)
            self.assertEqual(out["noauth_body"], "unauthorized")
            self.assertEqual(out["ok_status"], 200)
            self.assertIn("text/event-stream", out["ok_ct"])
            expected_sse = ('data: {"chunk": 1}\n\ndata: {"chunk": 2}\n\n'
                            "data: [DONE]\n\n")
            self.assertEqual(out["ok_text"], expected_sse)
            self.assertEqual(out["pass_status"], 200)
            self.assertEqual(out["pass_text"], expected_sse)
            self.assertEqual(out["chat_status"], 200)

            recs = out["records"]
            self.assertEqual(len(recs), 4, f"mock records: {recs}")
            self.assertFalse(recs[0]["auth_present"])
            self.assertTrue(all(r["auth_present"] for r in recs[1:]))
            # request index 2 is the only record where the client supplied
            # X-data-parallel-rank; all others must carry an injected rank.
            # (An injected rank can legally also equal "2", so do not filter
            # records by rank value alone.)
            passed = recs[2]
            self.assertEqual(passed["rank"], "2")
            self.assertTrue(passed["path"].startswith("/v1/"))
            self.assertTrue(passed["auth_present"])
            injected = recs[:2] + recs[3:]
            self.assertEqual(len(injected), 3)
            for r in injected:
                self.assertIn(int(r["rank"]), range(4))

            h1 = out["health1"]
            self.assertEqual(h1["in_flight"], [0, 0, 0, 0])
            self.assertEqual(h1["pending_prefill"], [0, 0, 0, 0])
            self.assertEqual(h1["routed_total"], 3)       # 401 + ok + chat
            self.assertEqual(h1["passthrough_total"], 3)  # health, records, health
            self.assertEqual(sum(h1["total_served"]), 3)
            self.assertEqual(sum(h1["total_served"]), h1["routed_total"])
            self.assertEqual(out["mock_health"], 200)
        finally:
            for proc in (router_proc, mock_proc):
                if proc is None:
                    continue
                try:
                    proc.terminate()
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    proc.wait(5)
                except Exception:
                    pass
            if router_proc is not None and router_proc.returncode not in (0, -15, None):
                try:
                    print("ROUTER_LOG", router_log.read_text()[-3000:])
                except Exception:
                    pass

    def test_11_e2e_gzip_decompress_forward_and_limit_errors(self) -> None:
        mock_port = _free_port()
        router_port = _free_port()
        while router_port == mock_port:
            router_port = _free_port()
        logdir = Path("/tmp/dp-router-test")
        logdir.mkdir(mode=0o700, exist_ok=True)
        mock_log = logdir / f"mock-gzip-{mock_port}.log"
        router_log = logdir / f"router-gzip-{router_port}.log"
        limit = 65_536
        mock_proc = None
        router_proc = None
        try:
            with mock_log.open("wb") as mf:
                mock_proc = subprocess.Popen(
                    [sys.executable, "-B", __file__, "--mock-upstream", str(mock_port)],
                    stdout=mf, stderr=mf, stdin=None, close_fds=True)
            with router_log.open("wb") as rf:
                router_proc = subprocess.Popen(
                    [sys.executable, "-B", str(_HERE / "dp_router.py"),
                     "--host", "127.0.0.1", "--port", str(router_port),
                     "--upsteam", f"http://127.0.0.1:{mock_port}",
                     "--dp-size", "4", "--max-body-size", str(limit)],
                    stdout=rf, stderr=rf, stdin=None, close_fds=True)
            _wait_tcp(mock_port)
            _wait_tcp(router_port)
            base = f"http://127.0.0.1:{router_port}"

            plain = _body("ALPHA gzip prefix payload")
            gz = gzip.compress(plain)
            bad = plain[:30] + b"not-gzip-garbage" * 2
            bomb_plain = b'{"model":"m","prompt":"' + b"A" * 200_000 + b'"}'
            bomb = gzip.compress(bomb_plain)

            async def client():
                out = {}
                async with aiohttp.ClientSession(trust_env=False,
                                                 timeout=aiohttp.ClientTimeout(total=30)) as s:
                    async with s.post(base + "/v1/completions",
                                      headers={"Authorization": GOOD_KEY,
                                               "Content-Encoding": "gzip"},
                                      data=gz) as resp:
                        out["gz_status"] = resp.status
                        out["gz_text"] = await resp.text()
                    async with s.post(base + "/v1/completions",
                                      headers={"Authorization": GOOD_KEY,
                                               "Content-Encoding": "gzip"},
                                      data=bad) as resp:
                        out["bad_status"] = resp.status
                    async with s.post(base + "/v1/completions",
                                      headers={"Authorization": GOOD_KEY,
                                               "Content-Encoding": "gzip"},
                                      data=bomb) as resp:
                        out["bomb_status"] = resp.status
                        out["bomb_text"] = await resp.text()
                    async with s.get(base + "/mock/records") as resp:
                        out["records"] = json.loads(await resp.text())
                    async with s.get(base + "/router/health") as resp:
                        out["health"] = json.loads(await resp.text())
                return out

            out = asyncio.run(client())
            self.assertEqual(out["gz_status"], 200)
            self.assertIn("data: [DONE]", out["gz_text"])
            self.assertEqual(out["bad_status"], 400)
            self.assertEqual(out["bomb_status"], 413)
            self.assertIn("exceeds limit", out["bomb_text"])

            recs = out["records"]
            self.assertEqual(len(recs), 1)
            rec = recs[0]
            self.assertEqual(rec["body_len"], len(plain))
            self.assertTrue(rec["body_is_json"])
            self.assertIsNone(rec["content_encoding"])
            self.assertIn(int(rec["rank"]), range(4))
            self.assertIsNotNone(rec["rank"])

            h = out["health"]
            self.assertEqual(h["gzip_requests_total"], 3)
            self.assertEqual(h["gzip_bytes_in"], len(gz) + len(bad) + len(bomb))
            self.assertEqual(h["gzip_bytes_out"], len(plain))
            self.assertEqual(h["routed_total"], 1)
            self.assertEqual(h["in_flight"], [0, 0, 0, 0])
        finally:
            for proc in (router_proc, mock_proc):
                if proc is None:
                    continue
                try:
                    proc.terminate()
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                try:
                    proc.wait(5)
                except Exception:
                    pass
            if router_proc is not None and router_proc.returncode not in (0, -15, None):
                try:
                    print("ROUTER_GZIP_LOG", router_log.read_text()[-3000:])
                except Exception:
                    pass


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--mock-upstream":
        sys.exit(_run_mock(int(sys.argv[2])))
    unittest.main(verbosity=2)
