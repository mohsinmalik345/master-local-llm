"""P7 API tests with a fake backend: no model, no network, < 5 s."""
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "projects" / "p7-local-llm-api"))
from backends import BackendUnavailable, FakeBackend  # noqa: E402
from server import Settings, TokenBucket, check_key, create_app  # noqa: E402

H = {"Authorization": "Bearer k1"}
BODY = {"messages": [{"role": "user", "content": "hi there"}]}


def client(**kw):
    s = Settings(backend="fake", api_keys=["k1", "k2"], **kw)
    return TestClient(create_app(s, FakeBackend(reply="a b c d")))


def test_health_ready_and_auth():
    with client() as c:
        assert c.get("/health").status_code == 200
        assert c.get("/ready").json()["ready"] is True
        assert c.post("/v1/chat/completions", json=BODY).status_code == 401
        assert c.post("/v1/chat/completions", json=BODY, headers={"Authorization": "Bearer nope"}).status_code == 401


def test_non_stream_schema():
    with client() as c:
        r = c.post("/v1/chat/completions", json={**BODY, "max_tokens": 3}, headers=H).json()
        assert r["object"] == "chat.completion"
        assert r["choices"][0]["message"]["content"] == "a b c"
        assert r["choices"][0]["finish_reason"] == "length"
        assert r["usage"] == {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}


def test_stream_sse_format():
    with client() as c:
        with c.stream("POST", "/v1/chat/completions", headers=H,
                      json={**BODY, "stream": True, "stream_options": {"include_usage": True}}) as r:
            assert r.headers["content-type"].startswith("text/event-stream")
            lines = [ln for ln in r.iter_lines() if ln]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(ln[6:]) for ln in lines[:-1]]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    text = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks if ch["choices"])
    assert text == "a b c d"
    assert chunks[-1]["usage"]["completion_tokens"] == 4


def test_rate_limit_and_metrics():
    with client(burst=2, rate_per_min=1) as c:
        codes = [c.post("/v1/chat/completions", json=BODY, headers=H).status_code for _ in range(3)]
        assert codes == [200, 200, 429]
        assert c.post("/v1/chat/completions", json=BODY, headers={"Authorization": "Bearer k2"}).status_code == 200
        m = c.get("/metrics").text
        assert 'p7_requests_total{status="429"} 1.0' in m and "p7_in_flight_requests 0.0" in m


def test_backend_unavailable_maps_to_503():
    s = Settings(backend="fake", api_keys=[])
    with TestClient(create_app(s, FakeBackend(fail_with=BackendUnavailable("CUDA out of memory")))) as c:
        r = c.post("/v1/chat/completions", json=BODY)
        assert r.status_code == 503 and "out of memory" in r.json()["error"]["message"]
        assert c.post("/v1/chat/completions", json=BODY).status_code == 503  # slot was released


def test_validation_and_limits():
    with client(max_prompt_chars=5) as c:
        assert c.post("/v1/chat/completions", json={"messages": []}, headers=H).status_code == 422
        assert c.post("/v1/chat/completions", json=BODY, headers=H).status_code == 400


def test_token_bucket_and_key_check():
    t = [0.0]
    b = TokenBucket(rate_per_s=1, burst=1, clock=lambda: t[0])
    assert b.take("a") == 0 and b.take("a") == pytest.approx(1.0)
    t[0] = 1.0
    assert b.take("a") == 0
    assert check_key("k2", ["k1", "k2"]) == "k2" and check_key("k", ["k1"]) is None
