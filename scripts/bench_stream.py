#!/usr/bin/env python3
"""Single-stream decode benchmark with speculative-decoding accounting.

One request at a time (concurrency 1) against a single DP rank endpoint, so the
number is the *single-stream* throughput that the deployment target is defined
on.  Reports:

  * stream tok/s       — median over repeats (primary metric, wall clock)
  * TTFT               — median time to first streamed token
  * acceptance / tps   — from /metrics delta (spec_decode_* counters)
  * ms/step            — decode wall time / forward passes implied by tps

Compared with a plain concurrency sweep, this script keeps a fixed
single-stream workload and adds the per-step decomposition, which is what makes
config-to-config A/B meaningful across vLLM Ascend versions.

Usage:
    python3 scripts/bench_stream.py                       # rank0 on :8022
    python3 scripts/bench_stream.py --base-url http://127.0.0.1:8021
    python3 scripts/bench_stream.py --repeats 5 --max-tokens 256 --spec-k 5
    python3 scripts/bench_stream.py --json logs/bench_stream.json

Requires: pip install aiohttp
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
import urllib.request

import aiohttp

PARAGRAPH = (
    "Transformer架构的核心是自注意力机制。对于输入序列X，通过可学习的权重矩阵W_Q、W_K、W_V"
    "将其投影到Query、Key、Value三个表示空间。注意力权重通过Q和K的点积计算，除以√d_k缩放后"
    "经softmax归一化，再与V相乘。多头注意力将QKV投影到多个子空间独立计算后拼接。"
    "位置编码注入位置信息，RoPE对Q和K应用旋转矩阵编码相对位置，外推性好。"
    "每层包含注意力子层、残差连接、LayerNorm、前馈网络FFN。现代变体用RMSNorm替代LayerNorm，"
    "用SwiGLU替代ReLU。GPT系列只用Decoder，BERT只用Encoder。大语言模型都基于Transformer。"
)


def read_spec_counters(base_url: str, headers: dict[str, str]) -> tuple[float, float]:
    """Return (accepted_tokens_total, draft_tokens_total)."""
    request = urllib.request.Request(base_url.rstrip("/") + "/metrics", headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        text = opener.open(request, timeout=10).read().decode()
    except Exception:
        return 0.0, 0.0
    accepted = drafted = 0.0
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        if "spec_decode_num_accepted_tokens_total" in line:
            accepted += float(line.split()[-1])
        elif "spec_decode_num_draft_tokens_total" in line:
            drafted += float(line.split()[-1])
    return accepted, drafted


async def one_request(session: aiohttp.ClientSession, url: str,
                      payload: dict) -> dict[str, float]:
    started = time.perf_counter()
    ttft = None
    last_token_at = None
    usage_tokens = 0
    chunks = 0
    async with session.post(url, json=payload,
                            timeout=aiohttp.ClientTimeout(total=1800)) as resp:
        async for raw in resp.content:
            line = raw.strip()
            if not line or line == b"data: [DONE]":
                continue
            if not line.startswith(b"data: "):
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage_tokens = chunk["usage"].get("completion_tokens", usage_tokens)
            choices = chunk.get("choices") or []
            if choices and choices[0].get("text"):
                if ttft is None:
                    ttft = time.perf_counter() - started
                last_token_at = time.perf_counter()
                chunks += 1
    total = time.perf_counter() - started
    tokens = usage_tokens or chunks
    decode_s = (last_token_at - started - ttft) if (ttft and last_token_at) else 0.0
    decode_s = max(decode_s, 1e-6)
    return {
        "ttft_ms": (ttft or 0.0) * 1000,
        "decode_s": decode_s,
        "total_s": total,
        "tokens": float(tokens),
        "tok_per_s": tokens / decode_s,
    }


async def run(args: argparse.Namespace) -> dict[str, object]:
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"
    payload = {
        "model": args.model,
        "prompt": PARAGRAPH * args.prompt_repeat,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    url = args.base_url.rstrip("/") + "/v1/completions"
    connector = aiohttp.TCPConnector(limit=4)
    async with aiohttp.ClientSession(connector=connector, headers=headers) as session:
        for _ in range(args.warmup):
            await one_request(session, url, payload)
        acc0, drf0 = read_spec_counters(args.base_url, headers)
        runs = []
        for i in range(args.repeats):
            r = await one_request(session, url, payload)
            runs.append(r)
            print(f"  run {i + 1}/{args.repeats}: {r['tok_per_s']:7.2f} tok/s | "
                  f"TTFT {r['ttft_ms']:6.1f} ms | {int(r['tokens'])} tokens")
        acc1, drf1 = read_spec_counters(args.base_url, headers)

    acc_d, drf_d = acc1 - acc0, drf1 - drf0
    acceptance = (acc_d / drf_d) if drf_d > 0 else 0.0
    tps = 1.0 + acceptance * args.spec_k if drf_d > 0 else 1.0
    tok = statistics.median(r["tok_per_s"] for r in runs)
    ttft = statistics.median(r["ttft_ms"] for r in runs)
    tokens = statistics.median(r["tokens"] for r in runs)
    decode_ms = statistics.median(r["decode_s"] for r in runs) * 1000
    forward = (tokens - 1) / tps if tokens > 1 and tps > 0 else 1.0
    step_ms = decode_ms / forward if forward > 0 else 0.0

    result = {
        "base_url": args.base_url,
        "max_tokens": args.max_tokens,
        "prompt_repeat": args.prompt_repeat,
        "repeats": args.repeats,
        "spec_k": args.spec_k,
        "stream_tok_s": round(tok, 2),
        "stream_tok_s_min": round(min(r["tok_per_s"] for r in runs), 2),
        "stream_tok_s_max": round(max(r["tok_per_s"] for r in runs), 2),
        "ttft_ms": round(ttft, 1),
        "completion_tokens": int(tokens),
        "acceptance": round(acceptance, 4),
        "tokens_per_step": round(tps, 3),
        "step_ms": round(step_ms, 2),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default=os.environ.get("DSV41_BENCH_URL", "http://127.0.0.1:8022"))
    parser.add_argument("--model", default=os.environ.get("DSV41_SERVED_NAME", "DeepSeek-V4.1-Flash-1214"))
    parser.add_argument("--api-key", default=(os.environ.get("DSV41_API_KEY")
                                              or os.environ.get("DSV41_W8A8_API_KEY")
                                              or os.environ.get("API_KEY", "")))
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--prompt-repeat", type=int, default=3, help="≈2K prompt at repeat=3")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--spec-k", type=int, default=5, help="num_speculative_tokens of the server")
    parser.add_argument("--json", default="", help="append the result as JSON to this file")
    args = parser.parse_args()

    result = asyncio.run(run(args))
    print()
    print(f"single-stream : {result['stream_tok_s']} tok/s "
          f"({result['stream_tok_s_min']}–{result['stream_tok_s_max']})")
    print(f"TTFT          : {result['ttft_ms']} ms")
    print(f"acceptance    : {result['acceptance']:.1%} "
          f"→ {result['tokens_per_step']} tok/step, {result['step_ms']} ms/step "
          f"({result['completion_tokens']} tokens)")
    if args.json:
        with open(args.json, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(f"recorded → {args.json}")


if __name__ == "__main__":
    main()
