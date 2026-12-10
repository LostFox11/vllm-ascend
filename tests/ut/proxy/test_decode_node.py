# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from examples.disaggregated_prefill_v1.decode_node import NodeScheduler, create_app


class Connected:
    async def is_disconnected(self):
        return False


def test_serial_affinity_and_overlapping_requests():
    async def run():
        scheduler = NodeScheduler(["a", "b", "c"], 2)
        a, b, c = scheduler.replicas
        for replica in scheduler.replicas:
            replica.ready = True
        request = Connected()
        for _ in range(3):
            assert await scheduler.acquire(request) is a
            await scheduler.release(a)
        assert await scheduler.acquire(request) is a
        assert await scheduler.acquire(request) is b
        await scheduler.release(b)
        assert await scheduler.acquire(request) is c
        await scheduler.release(c)
        await scheduler.release(a)
        assert await scheduler.acquire(request) is a
        await scheduler.release(a)

    asyncio.run(run())


def test_backpressure_and_cancelled_waiter():
    async def run():
        scheduler = NodeScheduler(["a", "b"], 1)
        request = Connected()
        for replica in scheduler.replicas:
            replica.ready = True
        a, b = await asyncio.gather(scheduler.acquire(request), scheduler.acquire(request))
        assert a is not b
        first, cancelled, second = [asyncio.create_task(scheduler.acquire(request)) for _ in range(3)]
        await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        await scheduler.release(a)
        assert await asyncio.wait_for(first, 1) is a
        assert not second.done()
        await scheduler.release(b)
        assert await asyncio.wait_for(second, 1) is b
        for replica in (a, b):
            await scheduler.release(replica)
            assert replica.active == 0 and replica.peak == 1
        b.ready = False
        with pytest.raises(ConnectionError):
            await scheduler.acquire(request)
        assert not scheduler.line

    asyncio.run(run())


def test_handoff_streaming_and_release(monkeypatch):
    requests = []

    async def backend(request):
        if request.url.path == "/health":
            return httpx.Response(200)
        requests.append((request.headers["x-request-id"], request.content))
        if requests[-1][0] == "bad":
            return httpx.Response(422, stream=httpx.ByteStream(b"bad request"))
        return httpx.Response(
            200,
            stream=httpx.ByteStream(b'data: {"a":1}\n\ndata: [DONE]\n\n'),
            headers={"content-type": "text/event-stream"},
        )

    client_factory = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client_factory(transport=httpx.MockTransport(backend), **kw))
    app = create_app(["http://decode"], 1)
    with TestClient(app) as client:
        body = b'{"kv_transfer_params":{"remote_engine_id":"p"},"stream":true}'
        r = client.post("/v1/chat/completions", content=body, headers={"x-request-id": "one"})
        assert r.status_code == 200 and r.content == b'data: {"a":1}\n\ndata: [DONE]\n\n'
        r = client.post("/v1/completions", content=body, headers={"x-request-id": "bad"})
        assert r.status_code == 422 and r.content == b"bad request"
        assert requests == [("one", body), ("bad", body)]
        snapshot = client.get("/healthcheck").json()
        assert snapshot["replicas"][0]["completed"] == 2
        assert snapshot["replicas"][0]["active"] == 0
