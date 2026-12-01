"""
Tests for model-cost-map loading: the model-count integrity check (which must
count actual model entries, not reserved meta keys) and the extraction of the
``fallback_generalizations`` block out of the raw map.
"""

import json
import os
import sys
from hashlib import sha256
from pathlib import Path

import pytest

sys.path.insert(0, os.path.abspath("../../.."))

from litellm.litellm_core_utils.fallback_generalizations import (
    get_fallback_generalization_rules,
    match_capability_generalizations,
    match_routing_generalization,
    set_fallback_generalizations,
)
from litellm.litellm_core_utils.get_model_cost_map import (
    FALLBACK_GENERALIZATIONS_KEY,
    GetModelCostMap,
    _count_model_entries,
    _finalize_model_cost_map,
    get_model_cost_map,
    get_model_cost_map_source_info,
)


def _load_root_cost_map() -> dict:
    path = os.path.join(os.path.dirname(__file__), "../../../model_prices_and_context_window.json")
    with open(path) as f:
        return json.load(f)


def _make_models(n: int) -> dict:
    return {f"model-{i}": {"litellm_provider": "openai", "mode": "chat"} for i in range(n)}


@pytest.mark.parametrize(
    ("model", "input_tokens", "output_tokens"),
    [("gpt-6.2-astra", 922000, 128000), ("gpt-6.1-sol", 922000, 128000), ("claude-sonnet-4-6", 1000000, 128000)],
)
def test_offline_snapshot_preserves_served_model_capabilities(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    cost_map = get_model_cost_map("http://127.0.0.1:1/unavailable.json")
    assert cost_map[model]["max_input_tokens"] == input_tokens
    assert cost_map[model]["max_output_tokens"] == output_tokens
    assert cost_map[model]["supports_function_calling"] is True
    assert cost_map[model]["supports_vision"] is True
    assert get_model_cost_map_source_info() == {
        "source": "local",
        "url": None,
        "is_env_forced": True,
        "fallback_reason": None,
    }


def test_bundled_model_snapshot_matches_reviewed_upstream_bytes() -> None:
    root = Path(__file__).resolve().parents[3]
    provenance = json.loads((root / "litellm/model_metadata_snapshot.json").read_text())
    for path in ("model_prices_and_context_window.json", "litellm/model_prices_and_context_window_backup.json"):
        assert sha256((root / path).read_bytes()).hexdigest() == provenance["sha256"]


def test_count_model_entries_excludes_reserved_keys():
    m = _make_models(3)
    m["sample_spec"] = {"foo": "bar"}
    m[FALLBACK_GENERALIZATIONS_KEY] = {"rules": []}
    assert _count_model_entries(m) == 3


def test_validation_rejects_truly_shrunk_file_even_with_meta_keys():
    """A file with only a handful of real models must be rejected as corrupt,
    and the extra meta keys must not inflate the count past the minimum."""
    shrunk = _make_models(5)
    shrunk["sample_spec"] = {"foo": "bar"}
    shrunk[FALLBACK_GENERALIZATIONS_KEY] = {"rules": [{"name": "x"}]}

    assert (
        GetModelCostMap.validate_model_cost_map(
            fetched_map=shrunk,
            backup_model_count=2000,
            min_model_count=50,
        )
        is False
    )


def test_validation_accepts_healthy_file_with_meta_keys():
    healthy = _make_models(2000)
    healthy["sample_spec"] = {"foo": "bar"}
    healthy[FALLBACK_GENERALIZATIONS_KEY] = {"rules": []}

    assert (
        GetModelCostMap.validate_model_cost_map(
            fetched_map=healthy,
            backup_model_count=2000,
            min_model_count=50,
        )
        is True
    )


def test_validation_rejects_significant_shrink_vs_backup():
    # 600 real models vs a 2000-model backup is below the 50% shrink threshold.
    shrunk = _make_models(600)
    shrunk[FALLBACK_GENERALIZATIONS_KEY] = {"rules": []}
    assert (
        GetModelCostMap.validate_model_cost_map(
            fetched_map=shrunk,
            backup_model_count=2000,
            min_model_count=50,
            max_shrink_ratio=0.5,
        )
        is False
    )


def test_finalize_pops_key_and_installs_rules():
    previous = list(get_fallback_generalization_rules())
    try:
        raw = _make_models(2)
        raw[FALLBACK_GENERALIZATIONS_KEY] = {
            "rules": [
                {
                    "name": "rule",
                    "pattern": r"^widget-",
                    "model_info": {"litellm_provider": "openai"},
                }
            ]
        }
        finalized = _finalize_model_cost_map(raw)

        # The reserved key is removed from the returned model map ...
        assert FALLBACK_GENERALIZATIONS_KEY not in finalized
        # ... and its rules are installed into the generalizations module.
        assert match_routing_generalization("widget-9") == "openai"
    finally:
        set_fallback_generalizations(previous)


def test_finalize_with_no_block_clears_rules():
    previous = list(get_fallback_generalization_rules())
    try:
        set_fallback_generalizations([{"name": "stale", "pattern": r"^x", "model_info": {"a": 1}}])
        _finalize_model_cost_map(_make_models(2))
        assert match_capability_generalizations("x-1") is None
    finally:
        set_fallback_generalizations(previous)


def test_shipped_backup_carries_the_claude_routing_rules():
    """The bundled backup must ship the Claude routing rules so a fresh install
    (or an offline fallback) routes unknown Claude models without code changes.
    Bedrock-syntax ids must hit the bedrock rule before the bare-id Anthropic rule."""
    backup = GetModelCostMap.load_local_model_cost_map()
    rules = backup.get(FALLBACK_GENERALIZATIONS_KEY, {}).get("rules", [])
    names = [r.get("name") for r in rules]
    assert names.index("bedrock-claude-ids") < names.index("anthropic-claude-ids")

    previous = list(get_fallback_generalization_rules())
    try:
        set_fallback_generalizations(rules)
        assert match_routing_generalization("claude-opus-4-9") == "anthropic"
        assert match_routing_generalization("global.anthropic.claude-opus-4-9") == "bedrock"
    finally:
        set_fallback_generalizations(previous)


def test_shipped_routing_rules_never_match_through_an_unrecognized_namespace():
    """Routing rules decide ``litellm_provider`` for otherwise-unknown ids, and the
    proxy's wildcard access check (``can_key_call_model`` with a ``bedrock/*`` key)
    trusts that inference: it rebuilds ``{provider}/{model}`` and matches it against
    the key's patterns. A routing pattern that matches as a substring lets
    ``bedrockz/anthropic.claude-...`` resolve to bedrock and slip through a
    ``bedrock/*`` key, so every shipped routing rule must anchor to the start of
    the name and never match an id carrying an unrecognized namespace prefix."""
    backup = GetModelCostMap.load_local_model_cost_map()
    rules = backup[FALLBACK_GENERALIZATIONS_KEY]["rules"]

    routing_rules = [r for r in rules if "litellm_provider" in r["model_info"]]
    assert routing_rules
    assert all(r["pattern"].startswith("^") for r in routing_rules)

    previous = list(get_fallback_generalization_rules())
    try:
        set_fallback_generalizations(rules)
        for bedrock_id in [
            "anthropic.claude-3-5-sonnet-20240620-v1:0",
            "anthropic.claude-v2:1",
            "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            "us-gov.anthropic.claude-3-5-sonnet-20240620-v1:0",
            "global.anthropic.claude-fable-5-20260120-v1:0",
        ]:
            assert match_routing_generalization(bedrock_id) == "bedrock", bedrock_id
        for namespaced in [
            "bedrockz/anthropic.claude-3-5-sonnet-20240620",
            "bedrockz/us.anthropic.claude-3-5-sonnet-20240620-v1:0",
            "bedrockz/claude-3-5-sonnet-20240620",
        ]:
            assert match_routing_generalization(namespaced) is None, namespaced
    finally:
        set_fallback_generalizations(previous)


def test_shipped_backup_marks_claude_4_6_plus_adaptive_not_4_0():
    """Adaptive thinking is data, not code. The bundled backup must carry
    supports_adaptive_thinking on genuine Claude >= 4.6 entries (every provider
    route) and on the version-gated anthropic-claude-adaptive-thinking rule for
    unmapped future Claudes, while leaving the dated Claude 4.0 names
    ("...-4-20250514") unflagged so a date can never be mistaken for a 4.6+ minor
    version. The version-neutral claude-family-baseline capability rule must not flag
    it, so an unmapped sub-4.6 name resolves but stays non-adaptive. The adaptive rule
    carries only its delta; capability unioning stacks it onto the baseline, so the
    baseline block is never duplicated across rules and no rule needs ``extends``."""
    backup = GetModelCostMap.load_local_model_cost_map()

    rules = backup[FALLBACK_GENERALIZATIONS_KEY]["rules"]
    baseline_rule = next(r for r in rules if r.get("name") == "claude-family-baseline")
    adaptive_rule = next(r for r in rules if r.get("name") == "claude-adaptive-thinking")
    assert "supports_adaptive_thinking" not in baseline_rule["model_info"]
    assert "litellm_provider" not in baseline_rule["model_info"]
    assert adaptive_rule["model_info"] == {"supports_adaptive_thinking": True}
    assert all("extends" not in r for r in rules)

    for adaptive in [
        "anthropic.claude-opus-4-8",
        "vertex_ai/claude-opus-4-6@default",
        "us.anthropic.claude-sonnet-4-6",
        "openrouter/anthropic/claude-opus-4.7",
        "azure_ai/claude-opus-4-7",
    ]:
        assert backup[adaptive]["supports_adaptive_thinking"] is True, adaptive

    for non_adaptive in [
        "claude-opus-4-20250514",
        "us.anthropic.claude-opus-4-20250514-v1:0",
        "claude-opus-4-5",
    ]:
        assert "supports_adaptive_thinking" not in backup[non_adaptive], non_adaptive


@pytest.mark.parametrize(
    "cost_map",
    [_load_root_cost_map(), GetModelCostMap.load_local_model_cost_map()],
    ids=["root", "bundled_backup"],
)
def test_azure_ai_claude_1m_context_entries(cost_map: dict):
    """Microsoft Foundry serves a 1M-token context window for Opus 4.6+ and Sonnet
    4.6+, so the ``azure_ai`` entries must not advertise the 200k cap that made
    context-aware clients compact prompts early (LIT-4406). Both the root map (used
    by default network loading) and the bundled fallback are checked so the two can
    never drift apart."""
    for model in [
        "azure_ai/claude-opus-4-6",
        "azure_ai/claude-opus-4-7",
        "azure_ai/claude-opus-4-8",
        "azure_ai/claude-opus-5",
        "azure_ai/claude-sonnet-5",
        "azure_ai/claude-sonnet-4-6",
    ]:
        assert cost_map[model]["max_input_tokens"] == 1000000, model

    for model in [
        "azure_ai/claude-opus-4-1",
        "azure_ai/claude-opus-4-5",
        "azure_ai/claude-sonnet-4-5",
        "azure_ai/claude-haiku-4-5",
    ]:
        assert cost_map[model]["max_input_tokens"] == 200000, model


@pytest.mark.parametrize(
    "model",
    [
        "openai/gemini-2.5-flash-thinking",
        "openai/gemini-3-flash",
        "openai/gemini-3.8-flash-high",
        "openai/gemini-3.8-flash-low",
        "openai/gemini-3.8-flash-medium",
        "openai/gemini-3.8-flash-tiered",
    ],
)
def test_offline_snapshot_preserves_gemini_generalizations(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    previous = list(get_fallback_generalization_rules())
    try:
        monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
        get_model_cost_map("http://127.0.0.1:1/unavailable.json")
        info = match_capability_generalizations(model)
        assert info is not None
        assert info["supports_vision"] is True
        assert info["supports_function_calling"] is True
        assert "max_input_tokens" not in info and "max_output_tokens" not in info
        assert "input_cost_per_token" not in info and "output_cost_per_token" not in info
    finally:
        set_fallback_generalizations(previous)


def test_bundled_fallback_rules_match_the_reviewed_upstream_block() -> None:
    root = Path(__file__).resolve().parents[3]
    provenance = json.loads((root / "litellm/model_metadata_snapshot.json").read_text())
    for path in ("model_prices_and_context_window.json", "litellm/model_prices_and_context_window_backup.json"):
        rules = json.loads((root / path).read_text())[FALLBACK_GENERALIZATIONS_KEY]
        observed = sha256(json.dumps(rules, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        assert observed == provenance["fallback_generalizations_sha256"]
