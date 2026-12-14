"""Unit tests for Gemini Developer API JSON Schema sanitization and explicit Pydantic schemas."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import _transformers as genai_transformers
from google.genai import types as genai_types
from pydantic import BaseModel, ConfigDict, Field

from app.agents.critic import CriticAuditPayload
from app.agents.writer import WriterDraftPayload
from app.config import Settings
from app.pipeline.orchestrator import ChartScriptPayload
from app.schemas.pipeline import (
    AssignedTable,
    CriticReport,
    ExecutionPlan,
    Outline,
    OutlineSection,
)
from app.schemas.profile import (
    ProfessorProfile,
    SourcePriorityConfig,
    StructuralPreferencesConfig,
)
from app.services.compiler import TypstFixPayload
from app.services.llm_client import (
    LLMClient,
    prepare_response_schema_for_gemini,
    sanitize_schema_for_gemini,
)


def _find_forbidden_keys_recursive(
    node: Any,
    forbidden: frozenset[str],
    *,
    path: str = "$",
    inside_properties_map: bool = False,
) -> list[str]:
    """Recursively inspect every dict/list in a JSON Schema and return paths of any forbidden keys."""
    hits: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            child_path = f"{path}.{key}"
            if not inside_properties_map and key in forbidden:
                hits.append(child_path)
            if key == "properties" and isinstance(value, dict):
                hits.extend(
                    _find_forbidden_keys_recursive(
                        value,
                        forbidden,
                        path=child_path,
                        inside_properties_map=True,
                    )
                )
            else:
                hits.extend(
                    _find_forbidden_keys_recursive(
                        value,
                        forbidden,
                        path=child_path,
                        inside_properties_map=False,
                    )
                )
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            hits.extend(
                _find_forbidden_keys_recursive(
                    item,
                    forbidden,
                    path=f"{path}[{idx}]",
                    inside_properties_map=False,
                )
            )
    return hits


def test_sanitize_nested_dict_and_extra_forbid_pydantic_model() -> None:
    """Nested `dict` fields, `list[dict]`, `$defs`/`$ref`, and `extra='forbid'` must emit ZERO `additionalProperties`."""

    class _DeepNested(BaseModel):
        model_config = ConfigDict(extra="forbid")

        title: str
        raw_metrics: dict[str, Any] = Field(default_factory=dict)
        score_map: dict[str, int] = Field(default_factory=dict)

    class _OuterModel(BaseModel):
        model_config = ConfigDict(extra="forbid")

        title: str
        nested_items: list[_DeepNested] = Field(default_factory=list)
        untyped_tables: list[dict[str, Any]] = Field(default_factory=list)
        optional_meta: dict[str, Any] | None = None
        optional_sub: _DeepNested | None = None

    raw_schema = _OuterModel.model_json_schema()
    # Confirm raw Pydantic schema WOULD fail Gemini Developer API because of additionalProperties & $defs
    assert _find_forbidden_keys_recursive(
        raw_schema, frozenset({"additionalProperties"})
    )

    prepared = prepare_response_schema_for_gemini(_OuterModel)

    forbidden = frozenset(
        {
            "additionalProperties",
            "additional_properties",
            "$schema",
            "$defs",
            "definitions",
            "$ref",
            "title",
        }
    )
    hits = _find_forbidden_keys_recursive(prepared, forbidden)
    assert hits == [], f"Unexpected forbidden keys remaining: {hits}"

    # Crucially, declared model fields literally named `title` must be preserved inside `properties`!
    assert "title" in prepared["properties"]
    nested_item_props = prepared["properties"]["nested_items"]["items"]["properties"]
    assert "title" in nested_item_props
    assert "raw_metrics" in nested_item_props
    assert "score_map" in nested_item_props
    assert prepared["properties"]["optional_sub"]["nullable"] is True
    assert "title" in prepared["properties"]["optional_sub"]["properties"]

    # Must also pass google-genai's Gemini Developer API (vertexai=False) schema transformer cleanly!
    fake_mldev_client = SimpleNamespace(vertexai=False)
    cfg = genai_types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=prepared,
    )
    transformed = genai_transformers.t_schema(fake_mldev_client, cfg.response_schema)
    assert transformed is not None


def test_sanitize_raw_schema_dict_removes_schema_title_and_additional_properties() -> (
    None
):
    """Direct `sanitize_schema_for_gemini` strips `$schema`, `title`, and nested `additionalProperties`."""
    raw = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "RootSchema",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "title": {"title": "Field Title", "type": "string"},
            "rows": {
                "title": "Rows",
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": {
                        "type": "object",
                        "additionalProperties": True,
                    },
                    "properties": {
                        "name": {"title": "Name", "type": "string"},
                    },
                },
            },
        },
    }

    cleaned = sanitize_schema_for_gemini(raw)
    forbidden = frozenset(
        {"additionalProperties", "additional_properties", "$schema", "title"}
    )
    assert _find_forbidden_keys_recursive(cleaned, forbidden) == []
    assert "title" in cleaned["properties"]
    assert cleaned["properties"]["title"] == {"type": "string"}
    assert "name" in cleaned["properties"]["rows"]["items"]["properties"]


@pytest.mark.parametrize(
    "schema_cls",
    [
        ExecutionPlan,
        Outline,
        CriticReport,
        CriticAuditPayload,
        WriterDraftPayload,
        ChartScriptPayload,
        TypstFixPayload,
        ProfessorProfile,
    ],
)
def test_all_application_response_schemas_are_gemini_developer_api_safe(
    schema_cls: type[BaseModel],
) -> None:
    """Every production Pydantic schema has no raw `additionalProperties` and passes mldev `t_schema`."""
    raw = schema_cls.model_json_schema()
    assert (
        _find_forbidden_keys_recursive(raw, frozenset({"additionalProperties"})) == []
    ), f"{schema_cls.__name__} emitted raw additionalProperties in model_json_schema()"

    prepared = prepare_response_schema_for_gemini(schema_cls)
    forbidden = frozenset(
        {
            "additionalProperties",
            "additional_properties",
            "$schema",
            "$defs",
            "definitions",
            "$ref",
            "title",
        }
    )
    assert _find_forbidden_keys_recursive(prepared, forbidden) == []

    fake_mldev_client = SimpleNamespace(vertexai=False)
    cfg = genai_types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=prepared,
    )
    transformed = genai_transformers.t_schema(fake_mldev_client, cfg.response_schema)
    assert transformed is not None


def test_assigned_table_and_profile_configs_explicit_models_and_legacy_compat() -> None:
    """Verify `AssignedTable`, `SourcePriorityConfig`, and `StructuralPreferencesConfig` work cleanly."""
    # Legacy dict with `table_title` coerces cleanly to `AssignedTable.title`
    sec = OutlineSection(
        id="sec_01",
        title="Phân tích tăng trưởng",
        target_words=500,
        assigned_tables=[
            {
                "table_title": "Bảng 1: Doanh thu 2021-2024",
                "source_file": "financials.xlsx",
                "sheet_name": "Summary",
                "columns": ["Year", "Revenue"],
                "purpose": "So sánh xu hướng doanh thu",
            }
        ],
    )
    assert isinstance(sec.assigned_tables[0], AssignedTable)
    assert sec.assigned_tables[0].title == "Bảng 1: Doanh thu 2021-2024"
    assert sec.assigned_tables[0].columns == ["Year", "Revenue"]

    profile = ProfessorProfile(
        source_priority={"min_recent_peer_reviewed": 8, "recent_years_window": 3},
        structural_preferences={"require_counter_arguments": False},
    )
    assert isinstance(profile.source_priority, SourcePriorityConfig)
    assert profile.source_priority.min_recent_peer_reviewed == 8
    assert isinstance(profile.structural_preferences, StructuralPreferencesConfig)
    assert profile.structural_preferences.require_counter_arguments is False


@pytest.mark.asyncio
async def test_llm_client_generate_structured_passes_sanitized_outline_schema() -> None:
    """`LLMClient.generate_structured` passes a sanitized `Outline` schema to `GenerateContentConfig`."""
    captured_configs: list[genai_types.GenerateContentConfig] = []

    outline_payload = Outline(
        title="Phân tích tăng trưởng bán lẻ Việt Nam",
        sections=[
            OutlineSection(
                id="sec_01",
                title="Thực trạng doanh thu",
                target_words=600,
                key_arguments=["So sánh tăng trưởng giai đoạn 2021-2024"],
                assigned_tables=[
                    AssignedTable(
                        title="Bảng 1: Doanh thu theo năm",
                        source_file="retail.xlsx",
                        sheet_name="Annual",
                        columns=["Year", "Revenue"],
                        purpose="Đối chiếu tốc độ tăng trưởng",
                    )
                ],
            )
        ],
    )

    class _FakeAsyncModels:
        async def generate_content(
            self, *, model: str, contents: Any, config: Any = None
        ) -> Any:
            del model, contents
            captured_configs.append(config)
            # Validate config against real mldev schema transformer (would raise if additionalProperties leaked)
            fake_mldev = SimpleNamespace(vertexai=False)
            genai_transformers.t_schema(fake_mldev, config.response_schema)
            return SimpleNamespace(
                parsed=outline_payload.model_dump(mode="json"),
                text=outline_payload.model_dump_json(),
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=_FakeAsyncModels()))
    settings = Settings(
        GEMINI_API_KEY="unit-test-key",
        MODEL_SMART="gemini-2.5-pro",
        MODEL_FAST="gemini-2.5-flash",
    )
    llm = LLMClient(settings=settings, client=fake_client, jitter=False)

    result = await llm.generate_structured("Build outline", Outline, tier="smart")
    assert isinstance(result, Outline)
    assert len(result.sections) == 1
    assert isinstance(result.sections[0].assigned_tables[0], AssignedTable)
    assert result.sections[0].assigned_tables[0].title == "Bảng 1: Doanh thu theo năm"

    assert len(captured_configs) == 1
    sent_schema = captured_configs[0].response_schema
    assert isinstance(sent_schema, dict)
    assert (
        _find_forbidden_keys_recursive(
            sent_schema,
            frozenset(
                {"additionalProperties", "additional_properties", "$defs", "$ref"}
            ),
        )
        == []
    )
