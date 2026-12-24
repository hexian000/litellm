import asyncio
import copy
from types import SimpleNamespace
from typing import Any, Dict
from unittest.mock import AsyncMock

import httpx
import orjson
import pytest
from fastapi import FastAPI
from starlette.requests import Request
from starlette.responses import Response

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.image_endpoints import endpoints
from litellm.proxy.usage_journal.lifecycle import configure
from litellm.proxy.usage_journal.protocol import contract_digest


@pytest.mark.asyncio
async def test_image_generation_prompt_rerouting(monkeypatch):
    """Ensure image prompts are exposed to guardrails and restored afterwards."""

    async def fake_add_litellm_data_to_request(**kwargs):
        return kwargs["data"]

    async def fake_update_request_status(**_: Any) -> None:
        await asyncio.sleep(0)

    proxy_logger_calls: Dict[str, Any] = {}

    async def fake_pre_call_hook(*, user_api_key_dict, data, call_type):  # type: ignore[override]
        proxy_logger_calls["pre_call_input"] = copy.deepcopy(data)
        modified = {
            **data,
            "messages": [
                {
                    "role": "user",
                    "content": "sanitized prompt",
                }
            ],
        }
        return modified

    async def fake_post_call_failure_hook(**_: Any) -> None:
        return None

    async def fake_post_call_success_hook(*, data, user_api_key_dict, response):
        return response

    async def fake_post_call_response_headers_hook(**kwargs):
        return {"x-callback-test": "value"}

    fake_proxy_logger = SimpleNamespace(
        pre_call_hook=fake_pre_call_hook,
        update_request_status=fake_update_request_status,
        post_call_failure_hook=fake_post_call_failure_hook,
        post_call_success_hook=fake_post_call_success_hook,
        post_call_response_headers_hook=fake_post_call_response_headers_hook,
    )

    captured_route_request_data: Dict[str, Any] = {}

    async def fake_route_request(*, data, **kwargs):  # type: ignore[override]
        captured_route_request_data.update(data)

        async def _inner():
            class FakeResponse(dict):
                _hidden_params = {}

            return FakeResponse(result="ok")

        return _inner()

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/images/generations",
        "headers": [],
    }
    body = orjson.dumps({"prompt": "original prompt"})

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    request = Request(scope, receive)
    response = Response()
    user_api_key = UserAPIKeyAuth()

    monkeypatch.setattr(
        "litellm.proxy.proxy_server.add_litellm_data_to_request",
        fake_add_litellm_data_to_request,
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    monkeypatch.setattr("litellm.proxy.proxy_server.llm_router", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.proxy_config", {})
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.proxy_logging_obj", fake_proxy_logger
    )
    monkeypatch.setattr("litellm.proxy.proxy_server.user_model", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.version", "test-version")
    monkeypatch.setattr(
        "litellm.proxy.common_request_processing.ProxyBaseLLMRequestProcessing.get_custom_headers",
        classmethod(lambda *args, **kwargs: {}),
    )
    monkeypatch.setattr(
        "litellm.proxy.image_endpoints.endpoints.route_request", fake_route_request
    )

    result = await endpoints.image_generation(
        request=request,
        fastapi_response=response,
        user_api_key_dict=user_api_key,
    )
    await asyncio.sleep(0)

    assert result == {"result": "ok"}
    pre_call_input = proxy_logger_calls["pre_call_input"]
    assert pre_call_input["messages"][0]["content"] == "original prompt"
    assert captured_route_request_data["prompt"] == "sanitized prompt"
    assert "messages" not in captured_route_request_data
    assert response.headers.get("x-callback-test") == "value"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    (
        "/v1/images/generations",
        "/images/generations",
        "/openai/deployments/journal-image/images/generations",
    ),
)
async def test_image_generation_refuses_missing_journal_before_provider(
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    from litellm.proxy import proxy_server

    async def authenticate() -> UserAPIKeyAuth:
        return UserAPIKeyAuth()

    async def pre_call(
        *,
        user_api_key_dict: UserAPIKeyAuth,
        data: dict[str, object],
        call_type: str,
    ) -> dict[str, object]:
        return data

    app = FastAPI()
    app.include_router(endpoints.router)
    app.dependency_overrides[user_api_key_auth] = authenticate
    route = AsyncMock(side_effect=RuntimeError("provider reached without durable admission"))
    monkeypatch.setenv("LITELLM_USAGE_REPORT_TOKEN", "journal-test-token")
    monkeypatch.setattr(endpoints, "route_request", route)
    monkeypatch.setattr(
        proxy_server,
        "add_litellm_data_to_request",
        AsyncMock(
            return_value={
                "model": "openai/journal-image",
                "prompt": "test",
            }
        ),
    )
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        SimpleNamespace(
            pre_call_hook=pre_call,
            post_call_failure_hook=AsyncMock(),
        ),
    )
    configure(None)
    headers = {
        "x-guangrouter-usage-protocol": "litellm-usage/1",
        "x-guangrouter-usage-token": "journal-test-token",
        "x-guangrouter-usage-contract": contract_digest(),
        "x-guangrouter-usage-request": "image-request",
        "x-idempotency-key": "image-trace",
        "x-project-id": "project",
        "x-guangrouter-customer-model": "journal-image",
        "x-guangrouter-usage-mode": "active",
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        response = await client.post(path, headers=headers, json={"model": "journal-image", "prompt": "test"})
    assert response.status_code == 503, response.text
    assert response.json()["detail"] == "Durable usage journal is unavailable"
    route.assert_not_awaited()
