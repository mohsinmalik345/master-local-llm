"""Streaming client and small concurrency test for the P7 API (or any OpenAI-compatible server).

  python client.py --prompt "Explain the KV cache in one sentence."          # stream tokens, print TTFT and tok/s
  python client.py --concurrency 8 --requests 16 --max-tokens 64             # load test: status codes, TTFT, throughput
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import httpx


async def stream_chat(client: httpx.AsyncClient, prompt: str, max_tokens: int, echo: bool = False) -> dict:
    body = {"messages": [{"role": "user", "content": prompt}], "stream": True, "max_tokens": max_tokens,
            "stream_options": {"include_usage": True}}
    t0, t_first, pieces, usage = time.perf_counter(), None, 0, {}
    async with client.stream("POST", "/v1/chat/completions", json=body) as r:
        if r.status_code != 200:
            return {"status": r.status_code, "error": (await r.aread()).decode(errors="replace")[:200]}
        async for line in r.aiter_lines():           # SSE: "data: {...}" lines separated by blank lines
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            usage = chunk.get("usage") or usage
            for ch in chunk.get("choices", []):
                text = ch["delta"].get("content")
                if text:
                    t_first = t_first or time.perf_counter()
                    pieces += 1
                    if echo:
                        print(text, end="", flush=True)
    t_end = time.perf_counter()
    n = usage.get("completion_tokens") or pieces
    return {"status": 200, "ttft_s": (t_first or t_end) - t0, "total_s": t_end - t0, "tokens": n,
            "decode_tok_s": (n - 1) / (t_end - t_first) if t_first and n > 1 and t_end > t_first else None}


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--key", default="dev-key-1")
    ap.add_argument("--prompt", default="Explain the KV cache in two sentences.")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--requests", type=int, default=1)
    a = ap.parse_args()
    async with httpx.AsyncClient(base_url=a.url, headers={"Authorization": f"Bearer {a.key}"},
                                 timeout=300) as client:
        if a.concurrency == 1 and a.requests == 1:
            r = await stream_chat(client, a.prompt, a.max_tokens, echo=True)
            print("\n", {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
            return
        sem = asyncio.Semaphore(a.concurrency)

        async def one(i):
            async with sem:
                return await stream_chat(client, f"{a.prompt} (#{i})", a.max_tokens)
        t0 = time.perf_counter()
        results = await asyncio.gather(*(one(i) for i in range(a.requests)))
        wall = time.perf_counter() - t0
    ok = [r for r in results if r["status"] == 200]
    codes = {c: sum(r["status"] == c for r in results) for c in sorted({r["status"] for r in results})}
    print(f"requests {a.requests}, concurrency {a.concurrency}, status codes {codes}, wall {wall:.2f} s")
    if ok:
        ttft = sorted(r["ttft_s"] for r in ok)
        print(f"TTFT p50 {statistics.median(ttft):.3f} s, p95 {ttft[int(0.95 * (len(ttft) - 1))]:.3f} s; "
              f"aggregate {sum(r['tokens'] for r in ok) / wall:.1f} tok/s")


if __name__ == "__main__":
    asyncio.run(main())
