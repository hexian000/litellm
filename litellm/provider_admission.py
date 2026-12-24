from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from pydantic import TypeAdapter

if TYPE_CHECKING:
    from litellm.integrations.custom_logger import CustomLogger

PROTOCOL = "provider-admission/1"
REQUEST = TypeAdapter(Mapping[str, object])


def admission_callbacks(callbacks: Sequence[object]) -> tuple[CustomLogger, ...]:
    from litellm.integrations.custom_logger import CustomLogger

    return tuple(
        callback
        for callback in callbacks
        if isinstance(callback, CustomLogger)
        and (
            type(callback).pre_call_deployment_admission is not CustomLogger.pre_call_deployment_admission
            or type(callback).async_pre_call_deployment_admission
            is not CustomLogger.async_pre_call_deployment_admission
        )
    )


def without_hidden_retries(request: Mapping[str, object]) -> Mapping[str, object]:
    from openai import AsyncOpenAI, OpenAI

    client = request.get("client")
    if isinstance(client, (AsyncOpenAI, OpenAI)):
        return MappingProxyType({**request, "max_retries": 0, "client": client.with_options(max_retries=0)})
    return MappingProxyType({**request, "max_retries": 0})


@dataclass(frozen=True, slots=True)
class ProviderAdmissionContext:
    attempt_id: str
    log_id: str
    request_id: str | None
    deployment_id: str | None
    model: str
    call_type: str
    request: Mapping[str, object] = field(repr=False)


class ProviderAdmissionDenied(Exception):
    def __init__(
        self,
        reason: Literal["budget_exhausted", "cost_unavailable", "admission_unavailable", "unsupported_execution"],
    ) -> None:
        self.reason = reason
        self.status_code = 429 if reason == "budget_exhausted" else 503
        self.message = "Provider admission refused"
        self.model = ""
        self.llm_provider = ""
        super().__init__(self.message)


@contextmanager
def admission_guard() -> Iterator[None]:
    try:
        yield
    except ProviderAdmissionDenied:
        raise
    except Exception:
        raise ProviderAdmissionDenied("admission_unavailable") from None


def context(
    request: Mapping[str, object],
    call_type: str,
    *,
    attempt_id: str | None = None,
    request_id: str | None = None,
) -> ProviderAdmissionContext:
    info = request.get("model_info")
    model_info = REQUEST.validate_python(info) if isinstance(info, Mapping) else MappingProxyType({})
    deployment_id = model_info.get("id")
    log_id = request.get("litellm_call_id")
    model = request.get("model")
    return ProviderAdmissionContext(
        attempt_id=attempt_id or str(uuid4()),
        log_id=log_id if isinstance(log_id, str) else str(uuid4()),
        request_id=request_id,
        deployment_id=deployment_id if isinstance(deployment_id, str) else None,
        model=model if isinstance(model, str) else "unknown",
        call_type=call_type,
        request=MappingProxyType(dict(request)),
    )
