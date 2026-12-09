# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One HTTP endpoint for the HY4 decode node. Backends remain KV consumers."""

import argparse
import asyncio
from collections import deque
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse


@dataclass
class Replica:
    url: str
    active: int = 0
    ready: bool = False
    peak: int = 0
    completed: int = 0


class NodeScheduler:
    def __init__(self, backends: list[str], slots: int):
        backends = [url.rstrip("/") for url in backends]
        if slots <= 0 or not backends or len(set(backends)) != len(backends):
            raise ValueError("Specify positive capacity and distinct decode backends")
        self.replicas = [Replica(url) for url in backends]
        self.slots = slots
        self.changed = asyncio.Condition()
        self.line = deque()
        self.peak_queue = 0
        self.waited = 0

    @property
    def ready(self) -> bool:
        # These ranks execute MoE collectives in one expert-parallel group.
        return all(replica.ready for replica in self.replicas)

    async def acquire(self, request: Request) -> Replica:
        ticket = object()
        async with self.changed:
            self.line.append(ticket)
            waited = False
            try:
                while True:
                    if not self.ready:
                        raise ConnectionError("Decode expert-parallel group is unavailable")
                    if self.line[0] is ticket:
                        # Reuse the first rank for serial requests. Once requests
                        # overlap, spread work by load and then completion count.
                        if any(r.active for r in self.replicas):
                            replica = min(self.replicas, key=lambda r: (r.active, r.completed))
                        else:
                            replica = self.replicas[0]
                        if replica.active < self.slots:
                            replica.active += 1
                            replica.peak = max(replica.peak, replica.active)
                            return replica
                    if not waited:
                        self.waited += 1
                        waited = True
                    self.peak_queue = max(self.peak_queue, len(self.line))
                    try:
                        await asyncio.wait_for(self.changed.wait(), timeout=0.5)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            raise ConnectionAbortedError("Upstream disconnected while queued")
            finally:
                self.line.remove(ticket)
                self.changed.notify_all()

    async def release(self, replica):
        async with self.changed:
            replica.active -= 1
            replica.completed += 1
            self.changed.notify_all()

    def snapshot(self):
        return dict(
            slots_per_rank=self.slots,
            waiting=len(self.line),
            peak_waiting=self.peak_queue,
            waited=self.waited,
            replicas=[vars(r).copy() for r in self.replicas],
        )


class DecodeStream(StreamingResponse):
    """Hold the backend reservation until the response closes or the client disconnects."""

    def __init__(self, upstream, headers, finish):
        super().__init__(upstream.aiter_raw(), status_code=upstream.status_code, headers=headers)
        self.finish = finish

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await asyncio.shield(self.finish())


def create_app(backends: list[str], slots: int) -> FastAPI:
    scheduler = NodeScheduler(backends, slots)

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5), trust_env=False) as client:
            app.state.client = client

            async def check():
                async def ping(r):
                    try:
                        return (await client.get(r.url + "/health", timeout=2)).is_success
                    except httpx.RequestError:
                        return False

                statuses = await asyncio.gather(*(ping(r) for r in scheduler.replicas))
                async with scheduler.changed:
                    for replica, ok in zip(scheduler.replicas, statuses):
                        replica.ready = ok
                    scheduler.changed.notify_all()

            await check()

            async def monitor():
                while True:
                    await asyncio.sleep(3)
                    await check()

            task = asyncio.create_task(monitor())
            try:
                yield
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(lifespan=lifespan)
    app.state.scheduler = scheduler

    @app.get("/health")
    @app.get("/healthcheck")
    async def health():
        return JSONResponse(scheduler.snapshot(), status_code=200 if scheduler.ready else 503)

    @app.get("/v1/models")
    async def models():
        if not scheduler.ready:
            return JSONResponse({"error": "Decode expert-parallel group is unavailable"}, status_code=503)
        for replica in scheduler.replicas:
            if replica.ready:
                try:
                    r = await app.state.client.get(replica.url + "/v1/models", timeout=4)
                    if r.is_success:
                        return Response(r.content, media_type="application/json")
                except httpx.RequestError:
                    continue
        return JSONResponse({"error": "No healthy decode replicas"}, status_code=503)

    @app.post("/reset_prefix_cache")
    async def reset(request: Request):
        responses = await asyncio.gather(
            *(
                app.state.client.post(r.url + "/reset_prefix_cache", params=request.query_params, timeout=15)
                for r in scheduler.replicas
            ),
            return_exceptions=True,
        )
        ok = all(isinstance(r, httpx.Response) and r.is_success for r in responses)
        return JSONResponse({"success": ok}, status_code=200 if ok else 503)

    @app.post("/v1/chat/completions")
    @app.post("/v1/completions")
    async def generate(request: Request):
        body = await request.body()
        try:
            replica = await scheduler.acquire(request)
        except ConnectionAbortedError:
            return Response(status_code=499)
        except ConnectionError as exc:
            return JSONResponse({"error": str(exc)}, status_code=503)
        upstream = None
        released = False

        async def finish():
            nonlocal released
            if released:
                return
            released = True
            try:
                if upstream is not None:
                    await upstream.aclose()
            finally:
                await scheduler.release(replica)

        try:
            # Forward the original JSON body and request ID, including Mooncake handoff metadata.
            skip = {"host", "content-length", "connection", "transfer-encoding", "accept-encoding"}
            headers = {k: v for k, v in request.headers.items() if k.lower() not in skip}
            headers["accept-encoding"] = "identity"
            call = app.state.client.build_request(
                "POST", replica.url + request.url.path, content=body, params=request.query_params, headers=headers
            )
            upstream = await app.state.client.send(call, stream=True)
            outgoing = {
                k: v
                for k, v in upstream.headers.items()
                if k.lower() not in {"content-length", "connection", "transfer-encoding", "keep-alive"}
            }

            return DecodeStream(upstream, outgoing, finish)
        except httpx.RequestError as exc:
            await asyncio.shield(finish())
            return JSONResponse({"error": str(exc)}, status_code=502)
        except BaseException:
            await asyncio.shield(finish())
            raise

    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backend", action="append", required=True)
    p.add_argument("--slots-per-rank", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    args = p.parse_args()
    try:
        app = create_app(args.backend, args.slots_per_rank)
    except ValueError as exc:
        p.error(str(exc))
    uvicorn.run(app, host=args.host, port=args.port, workers=1, access_log=False)
