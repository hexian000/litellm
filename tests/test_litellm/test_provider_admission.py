from __future__ import annotations

import asyncio
import io
import json
import os
import threading
from collections import Counter
from collections.abc import AsyncIterator, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import MappingProxyType
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest
import pytest_asyncio

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.provider_admission import ProviderAdmissionContext, ProviderAdmissionDenied
from litellm.router_utils.cooldown_handlers import _get_cooldown_deployments
from litellm.types.router import RetryPolicy

if TYPE_CHECKING:
    from prisma import Prisma
    from prisma.client import TransactionManager

    from litellm.proxy.usage_journal.lifecycle import RequestHandle


class Supplier(ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.calls: Counter[str] = Counter()
        self.received = threading.Event()
        self.release = threading.Event()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        assert isinstance(self.server, Supplier)
        self.server.calls[self.path] += 1
        raw = self.rfile.read(int(self.headers.get("content-length", "0")))
        request = json.loads(raw) if "application/json" in self.headers.get("content-type", "") else {}
        if self.path.startswith("/slow/"):
            self.server.received.set()
            self.server.release.wait(timeout=5)
            return
        if self.path.startswith("/broken/"):
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"error":{"message":"supplier unavailable","type":"server_error"}}')
            return
        response = {
            "id": "chatcmpl-local",
            "object": "chat.completion",
            "created": 1,
            "model": "local-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        }
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream" if request.get("stream") else "application/json")
        self.end_headers()
        if request.get("stream"):
            chunk = {
                **response,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())
        else:
            self.wfile.write(json.dumps(response).encode())


@pytest.fixture
def supplier() -> Iterator[Supplier]:
    server = Supplier()
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield server
    finally:
        server.release.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


class Admission(CustomLogger):
    def __init__(self, rejected: frozenset[str], *, unavailable: bool = False) -> None:
        super().__init__()
        self.rejected = rejected
        self.unavailable = unavailable
        self.seen: tuple[ProviderAdmissionContext, ...] = ()

    def pre_call_deployment_admission(self, context: ProviderAdmissionContext) -> ProviderAdmissionDenied | None:
        self.seen += (context,)
        if self.unavailable:
            raise ConnectionError("budget store unavailable")
        return ProviderAdmissionDenied("budget_exhausted") if context.deployment_id in self.rejected else None


@pytest.fixture(autouse=True)
def isolated_callbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "callbacks", [])
    monkeypatch.setattr(litellm, "success_callback", [])
    monkeypatch.setattr(litellm, "failure_callback", [])
    monkeypatch.setattr(litellm, "_async_success_callback", [])
    monkeypatch.setattr(litellm, "_async_failure_callback", [])
    monkeypatch.setattr(litellm, "cache", None)
    monkeypatch.setattr(litellm, "num_retries", 0)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)


def router_for(supplier: Supplier, *, fallback: bool = False) -> litellm.Router:
    return litellm.Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/local-model",
                    "api_base": f"http://127.0.0.1:{supplier.server_port}/{name}/v1",
                    "api_key": "local-test-key",
                    "max_retries": 0,
                },
                "model_info": {"id": f"{name}-deployment"},
            }
            for name in ("limited", "allowed", "broken", "slow")
        ],
        num_retries=3,
        retry_after=0,
        retry_policy=RetryPolicy(RateLimitErrorRetries=4, InternalServerErrorRetries=0),
        fallbacks=[{"limited": ["allowed"]}] if fallback else [],
        allowed_fails=0,
        cooldown_time=60,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize("unavailable", (False, True))
async def test_router_refusal_never_reaches_supplier_or_health_counters(
    supplier: Supplier, stream: bool, unavailable: bool
) -> None:
    admission = Admission(frozenset({"limited-deployment"}), unavailable=unavailable)
    router = router_for(supplier)
    litellm.callbacks.append(admission)
    try:
        with pytest.raises(ProviderAdmissionDenied) as caught:
            await router.acompletion(model="limited", messages=[{"role": "user", "content": "hello"}], stream=stream)
        assert caught.value.reason == ("admission_unavailable" if unavailable else "budget_exhausted")
        assert len(admission.seen) == 1
        assert admission.seen[0].deployment_id == "limited-deployment"
        assert admission.seen[0].request["stream"] is stream
        assert supplier.calls.total() == 0
        assert router.fail_calls["openai/local-model"] == 0
        assert router.cache.get_cache(key="limited-deployment:fails") in (None, 0)
        assert _get_cooldown_deployments(router, parent_otel_span=None) == []
    finally:
        await litellm.close_litellm_async_clients()
        router.reset()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True))
async def test_only_configured_fallback_runs_and_keeps_distinct_attempts(supplier: Supplier, stream: bool) -> None:
    admission = Admission(frozenset({"limited-deployment"}))
    router = router_for(supplier, fallback=True)
    litellm.callbacks.append(admission)
    try:
        response = await router.acompletion(
            model="limited", messages=[{"role": "user", "content": "hello"}], stream=stream
        )
        if stream:
            chunks = [chunk async for chunk in response]
            assert any(chunk.choices[0].delta.content == "ok" for chunk in chunks)
        else:
            assert response.choices[0].message.content == "ok"
        assert tuple(item.deployment_id for item in admission.seen) == ("limited-deployment", "allowed-deployment")
        assert len({item.attempt_id for item in admission.seen}) == 2
        assert supplier.calls == Counter({"/allowed/v1/chat/completions": 1})
        assert router.fail_calls["openai/local-model"] == 0
        assert router.cache.get_cache(key="limited-deployment:fails") in (None, 0)
    finally:
        await litellm.close_litellm_async_clients()
        router.reset()


@pytest.mark.asyncio
async def test_real_supplier_failure_still_counts(supplier: Supplier) -> None:
    router = router_for(supplier)
    try:
        with pytest.raises(litellm.ServiceUnavailableError):
            await router.acompletion(model="broken", messages=[{"role": "user", "content": "hello"}])
        assert supplier.calls == Counter({"/broken/v1/chat/completions": 1})
        assert router.fail_calls["openai/local-model"] == 1
        assert router.cache.get_cache(key="broken-deployment:fails") == 1
        assert "broken-deployment" in _get_cooldown_deployments(router, parent_otel_span=None)
    finally:
        await litellm.close_litellm_async_clients()
        router.reset()


@pytest.mark.asyncio
async def test_admission_runs_after_cache_and_not_on_cache_hit(supplier: Supplier) -> None:
    from litellm.caching.caching import Cache

    admission = Admission(frozenset())
    litellm.callbacks.append(admission)
    litellm.cache = Cache(type="local")
    request = {
        "model": "openai/local-model",
        "messages": [{"role": "user", "content": "cache me"}],
        "model_info": {"id": "limited-deployment"},
        "api_base": f"http://127.0.0.1:{supplier.server_port}/limited/v1",
        "api_key": "local-test-key",
        "caching": True,
    }
    try:
        first = await litellm.acompletion(**request)
        await litellm.cache.async_add_cache(first.model_dump_json(), **request)
        admission.rejected = frozenset({"limited-deployment"})
        second = await litellm.acompletion(**request)
        await asyncio.sleep(0)
        assert first.choices[0].message.content == second.choices[0].message.content == "ok"
        assert len(admission.seen) == 1
        assert supplier.calls == Counter({"/limited/v1/chat/completions": 1})
    finally:
        await litellm.close_litellm_async_clients()


@pytest.mark.asyncio
async def test_admission_disables_sdk_retries_but_rechecks_router_retries(supplier: Supplier) -> None:
    from openai import AsyncOpenAI

    admission = Admission(frozenset())
    router = router_for(supplier)
    router.retry_policy = None
    router.num_retries = 1
    router.disable_cooldowns = True
    litellm.callbacks.append(admission)
    client = AsyncOpenAI(
        base_url=f"http://127.0.0.1:{supplier.server_port}/broken/v1", api_key="local-test-key", max_retries=5
    )
    try:
        with pytest.raises(litellm.ServiceUnavailableError):
            await router.acompletion(
                model="broken",
                messages=[{"role": "user", "content": "hello"}],
                client=client,
                max_retries=5,
                num_retries=1,
            )
        assert len(admission.seen) == 2
        assert len({item.attempt_id for item in admission.seen}) == 2
        assert supplier.calls == Counter({"/broken/v1/chat/completions": 2})
        assert client.max_retries == 5
        assert all(item.request["max_retries"] == 0 for item in admission.seen)
    finally:
        await client.close()
        await litellm.close_litellm_async_clients()
        router.reset()


def test_async_only_admission_refuses_sync_execution(supplier: Supplier) -> None:
    class AsyncOnly(CustomLogger):
        async def async_pre_call_deployment_admission(
            self, context: ProviderAdmissionContext
        ) -> ProviderAdmissionDenied | None:
            return None

    litellm.callbacks.append(AsyncOnly())
    with pytest.raises(ProviderAdmissionDenied) as caught:
        litellm.completion(
            model="openai/local-model",
            messages=[{"role": "user", "content": "hello"}],
            api_base=f"http://127.0.0.1:{supplier.server_port}/limited/v1",
            api_key="local-test-key",
        )
    assert caught.value.reason == "unsupported_execution"
    assert supplier.calls.total() == 0


def test_sync_sdk_uses_the_same_admission_contract(supplier: Supplier) -> None:
    admission = Admission(frozenset({"limited-deployment"}))
    litellm.callbacks.append(admission)
    with pytest.raises(ProviderAdmissionDenied):
        litellm.completion(
            model="openai/local-model",
            messages=[{"role": "user", "content": "hello"}],
            model_info={"id": "limited-deployment"},
            api_base=f"http://127.0.0.1:{supplier.server_port}/limited/v1",
            api_key="local-test-key",
            num_retries=3,
        )
    assert len(admission.seen) == 1
    assert supplier.calls.total() == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ("responses", "embedding", "image_generation", "transcription", "speech"))
async def test_non_chat_entrypoints_refuse_before_io(supplier: Supplier, operation: str) -> None:
    admission = Admission(frozenset({"limited-deployment"}))
    litellm.callbacks.append(admission)
    common = {
        "model": "openai/local-model",
        "model_info": {"id": "limited-deployment"},
        "api_base": f"http://127.0.0.1:{supplier.server_port}/limited/v1",
        "api_key": "local-test-key",
    }
    with pytest.raises(ProviderAdmissionDenied):
        match operation:
            case "responses":
                await litellm.aresponses(input="hello", **common)
            case "embedding":
                await litellm.aembedding(input=["hello"], **common)
            case "image_generation":
                await litellm.aimage_generation(prompt="hello", **common)
            case "transcription":
                await litellm.atranscription(file=io.BytesIO(b"fixture"), **common)
            case "speech":
                await litellm.aspeech(input="hello", voice="alloy", **common)
    assert len(admission.seen) == 1
    assert supplier.calls.total() == 0


def test_admission_context_is_frozen() -> None:
    from dataclasses import FrozenInstanceError

    from litellm.provider_admission import context

    value = context(
        MappingProxyType(
            {
                "model": "provider/model",
                "model_info": {"id": "deployment"},
                "api_key": "private-fixture-key",
            }
        ),
        "acompletion",
    )
    with pytest.raises(FrozenInstanceError):
        setattr(value, "attempt_id", "changed")
    assert value.deployment_id == "deployment"
    assert "private-fixture-key" not in repr(value)


@pytest.mark.asyncio
async def test_positional_arguments_are_available_for_cost_bounds(supplier: Supplier) -> None:
    admission = Admission(frozenset({"limited-deployment"}))
    litellm.callbacks.append(admission)
    messages = [{"role": "user", "content": "hello"}]
    with pytest.raises(ProviderAdmissionDenied):
        await litellm.acompletion(
            "openai/local-model",
            messages,
            max_tokens=7,
            model_info={"id": "limited-deployment"},
            api_base=f"http://127.0.0.1:{supplier.server_port}/limited/v1",
            api_key="local-test-key",
        )
    assert admission.seen[0].model == "openai/local-model"
    assert admission.seen[0].request["messages"] == messages
    assert admission.seen[0].request["max_tokens"] == 7
    assert supplier.calls.total() == 0


class JournalDatabase:
    def __init__(self, client: Prisma) -> None:
        self.writer_db = client

    def tx(self) -> TransactionManager:
        return self.writer_db.tx()


@pytest_asyncio.fixture(loop_scope="function")
async def journal() -> AsyncIterator[RequestHandle]:
    url = os.environ.get("LITELLM_USAGE_TEST_DATABASE_URL")
    if not url:
        pytest.skip("requires isolated migrated LITELLM_USAGE_TEST_DATABASE_URL")
    from prisma import Prisma

    from litellm.proxy.db.prisma_client import default_prisma_http_config
    from litellm.proxy.usage_journal import lifecycle
    from litellm.proxy.usage_journal.store import Admission as JournalAdmission
    from litellm.proxy.usage_journal.store import Store

    db = Prisma(datasource={"url": url}, http=default_prisma_http_config())
    await db.connect()
    store = Store(JournalDatabase(db), f"admission-{uuid4()}")
    identity = uuid4().hex[:26]
    row = await store.start(
        JournalAdmission(
            request_id=identity, trace_id=identity, project_id="test", customer_model="test", mode="active"
        )
    )
    handle = lifecycle.RequestHandle(store, row)
    previous = lifecycle._state.store
    lifecycle.configure(store)
    try:
        yield handle
    finally:
        await lifecycle.close_request(handle, "failure")
        await asyncio.gather(*lifecycle._state.pending)
        lifecycle.configure(previous)
        await db.execute_raw(
            "DELETE FROM litellm_usage.recovery WHERE attempt_id IN "
            "(SELECT id FROM litellm_usage.attempt WHERE request_id=$1)",
            row.id,
        )
        await db.execute_raw("DELETE FROM litellm_usage.attempt WHERE request_id=$1", row.id)
        await db.execute_raw("DELETE FROM litellm_usage.outbox WHERE request_id=$1", row.id)
        await db.execute_raw("DELETE FROM litellm_usage.request WHERE id=$1", row.id)
        await db.execute_raw(
            "UPDATE litellm_usage.control SET "
            "pending=(SELECT count(*) FROM litellm_usage.outbox WHERE disposition!='delivered'), "
            "open_requests=(SELECT count(*) FROM litellm_usage.request WHERE closed_at IS NULL), "
            "unknown_attempts=(SELECT count(*) FROM litellm_usage.attempt WHERE NOT usage_known) WHERE id=1"
        )
        await db.disconnect()


@pytest.mark.asyncio
async def test_journal_correlates_refusal_and_successful_fallback(supplier: Supplier, journal: RequestHandle) -> None:
    from litellm.proxy.usage_journal.lifecycle import current_request, persist

    admission = Admission(frozenset({"limited-deployment"}))
    router = router_for(supplier, fallback=True)
    litellm.callbacks.append(admission)
    token = current_request.set(journal)
    try:
        response = await router.acompletion(model="limited", messages=[{"role": "user", "content": "hello"}])
        assert response.choices[0].message.content == "ok"
        assert len(journal.attempts) == 2
        refused, accepted = journal.attempts
        assert refused.body is not None and accepted.body is not None
        assert refused.body.supplierAttempted is False
        assert refused.body.outcome == "failure"
        assert refused.body.usage.model_dump() == {
            "state": "known",
            "promptTokens": 0,
            "completionTokens": 0,
            "cacheReadTokens": 0,
        }
        assert accepted.body.supplierAttempted is True
        assert accepted.body.outcome == "success"
        assert tuple(
            (ctx.attempt_id, ctx.log_id, ctx.request_id, ctx.deployment_id) for ctx in admission.seen
        ) == tuple((item.row.id, item.row.log_id, journal.row.id, item.row.deployment_id) for item in journal.attempts)
        count = await journal.store.database.writer_db.query_raw(
            "SELECT count(*)::int AS count FROM litellm_usage.outbox WHERE request_id=$1 "
            "AND payload->'body'->>'type'='attempt.finished'",
            journal.row.id,
        )
        await persist(journal, refused)
        await persist(journal, accepted)
        assert (
            await journal.store.database.writer_db.query_raw(
                "SELECT count(*)::int AS count FROM litellm_usage.outbox WHERE request_id=$1 "
                "AND payload->'body'->>'type'='attempt.finished'",
                journal.row.id,
            )
            == count
        )
        assert supplier.calls == Counter({"/allowed/v1/chat/completions": 1})
    finally:
        current_request.reset(token)
        await litellm.close_litellm_async_clients()
        router.reset()


@pytest.mark.asyncio
async def test_concurrent_candidates_keep_separate_durable_admissions(
    supplier: Supplier, journal: RequestHandle
) -> None:
    from litellm.proxy.usage_journal.lifecycle import current_request

    admission = Admission(frozenset({"limited-deployment"}))
    router = router_for(supplier)
    litellm.callbacks.append(admission)
    token = current_request.set(journal)
    try:
        results = await asyncio.gather(
            *(
                router.acompletion(model=name, messages=[{"role": "user", "content": "hello"}])
                for name in ("limited", "allowed", "limited", "allowed")
            ),
            return_exceptions=True,
        )
        assert sum(isinstance(result, ProviderAdmissionDenied) for result in results) == 2
        assert sum(isinstance(result, litellm.ModelResponse) for result in results) == 2
        assert len(admission.seen) == len(journal.attempts) == 4
        assert len({ctx.attempt_id for ctx in admission.seen}) == len({ctx.log_id for ctx in admission.seen}) == 4
        assert {ctx.attempt_id for ctx in admission.seen} == {item.row.id for item in journal.attempts}
        assert all(item.body is not None for item in journal.attempts)
        assert supplier.calls == Counter({"/allowed/v1/chat/completions": 2})
        assert router.fail_calls["openai/local-model"] == 0
    finally:
        current_request.reset(token)
        await litellm.close_litellm_async_clients()
        router.reset()


@pytest.mark.asyncio
@pytest.mark.parametrize("after_dispatch", (False, True))
async def test_journal_distinguishes_cancelled_admission_from_unknown_supplier(
    supplier: Supplier, journal: RequestHandle, after_dispatch: bool
) -> None:
    from litellm.proxy.usage_journal.lifecycle import current_request

    entered = asyncio.Event()
    release = asyncio.Event()

    class BlockingAdmission(CustomLogger):
        async def async_pre_call_deployment_admission(
            self, context: ProviderAdmissionContext
        ) -> ProviderAdmissionDenied | None:
            entered.set()
            if not after_dispatch:
                await release.wait()
            return None

    router = router_for(supplier)
    litellm.callbacks.append(BlockingAdmission())
    token = current_request.set(journal)
    task = asyncio.create_task(router.acompletion(model="slow", messages=[{"role": "user", "content": "hello"}]))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        if after_dispatch:
            assert await asyncio.to_thread(supplier.received.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(journal.attempts) == 1
        body = journal.attempts[0].body
        assert body is not None
        assert body.supplierAttempted is after_dispatch
        assert body.outcome == ("unknown" if after_dispatch else "failure")
        assert (body.endedAt is None) is after_dispatch
        assert body.usage.state == ("unknown" if after_dispatch else "known")
        assert supplier.calls.total() == (1 if after_dispatch else 0)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        supplier.release.set()
        current_request.reset(token)
        await litellm.close_litellm_async_clients()
        router.reset()


@pytest.mark.asyncio
async def test_capability_reports_admission_contract(journal: RequestHandle, monkeypatch: pytest.MonkeyPatch) -> None:
    from starlette.requests import Request

    from litellm.proxy.usage_journal import runtime

    monkeypatch.setenv("LITELLM_USAGE_REPORT_TOKEN", "local-capability-token")
    monkeypatch.setattr(runtime._state, "store", journal.store)
    headers = [(b"authorization", b"Bearer local-capability-token")]
    legacy = await runtime.capability(Request({"type": "http", "headers": headers}))
    assert set(legacy) == {"protocol", "instanceId", "contractDigest"}
    response = await runtime.capability(
        Request(
            {
                "type": "http",
                "headers": headers + [(b"x-litellm-provider-admission-protocol", b"provider-admission/1")],
            }
        )
    )
    assert response["providerAdmissionProtocol"] == "provider-admission/1"
    assert response["instanceId"] == journal.store.instance_id
