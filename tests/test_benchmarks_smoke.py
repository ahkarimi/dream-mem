"""Smoke tests for Phase C benchmark suites, report rendering, and pacing/extra_body."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from benchmarks.locomo import (
    _build_smoke_sample,
    _SmokeChat,
    _SmokeJudge,
    parse_locomo_datetime,
    run_locomo,
)
from benchmarks.longmemeval import (
    _build_smoke_items,
    parse_lme_datetime,
    run_longmemeval,
)
from benchmarks.longmemeval import _SmokeChat as _LmeSmokeChat
from benchmarks.longmemeval import _SmokeJudge as _LmeSmokeJudge
from benchmarks.report import render_report_markdown
from benchmarks.unfair_advantage import (
    run_prefix_cache_audit,
    run_scale_microbench,
    run_security_and_governance_suite,
)
from dream_mem import (
    EmbeddingConfig,
    LLMConfig,
    LLMMessage,
    OpenAICompatEmbedder,
    OpenAICompatLLM,
)


def test_offline_unfair_advantage_scorecard() -> None:
    pc = run_prefix_cache_audit()
    assert pc["naive_distinct_system_hashes"] == 40
    assert pc["dream_mem_distinct_system_hashes"] == 1
    assert pc["dream_mem_cacheable_pct"] == 100.0
    assert pc["frozen_snapshot_intact"] == "40/40"

    sg = run_security_and_governance_suite()
    assert sg["total_probes"] == 60
    assert sg["total_passed"] == 60
    assert sg["pass_rate_pct"] == 100.0

    sc = run_scale_microbench()
    assert sc["episodes"] == 1000
    assert sc["derived_files"] == 500
    assert sc["active_recipes"] == 100
    assert sc["load_recipe_cached"]["p50_ms"] >= 0.0
    assert sc["fts5_search_hydrated"]["p50_ms"] >= 0.0


def test_locomo_and_longmemeval_smoke_and_date_parsers() -> None:
    dt_loc = parse_locomo_datetime("1:56 pm on 8 May, 2023")
    assert (dt_loc.year, dt_loc.month, dt_loc.day) == (2023, 5, 8)
    dt_lme = parse_lme_datetime("2023/05/20 (Sat) 02:21")
    assert (dt_lme.year, dt_lme.month, dt_lme.day, dt_lme.hour) == (2023, 5, 20, 2)

    sample = _build_smoke_sample()
    loc_report = run_locomo(
        sample,
        sample["qa"],
        ["no_memory", "full_context", "vector_rag", "dream_mem_fts"],
        chat=_SmokeChat(),
        judge_llm=_SmokeJudge(),
        run_dream=False,
    )
    assert len(loc_report.arms) == 4
    md = render_report_markdown(loc_report.model_dump())
    assert "| `dream_mem_fts` |" in md

    lme_report = run_longmemeval(
        _build_smoke_items(),
        ["no_memory", "full_context", "vector_rag", "dream_mem_fts"],
        chat=_LmeSmokeChat(),
        judge_llm=_LmeSmokeJudge(),
        run_dream=False,
    )
    assert len(lme_report.arms) == 4
    lme_md = render_report_markdown(lme_report.model_dump())
    assert "abstention" in lme_md
    assert "knowledge-update" in lme_md


def test_extra_body_forwarded_for_llm_and_embedder(tmp_path: Path) -> None:
    seen_llm: list[dict[str, object]] = []
    seen_emb: list[dict[str, object]] = []

    def llm_h(request: httpx.Request) -> httpx.Response:
        seen_llm.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "{}"}}], "usage": {}},
        )

    def emb_h(request: httpx.Request) -> httpx.Response:
        seen_emb.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]})

    with OpenAICompatLLM(
        LLMConfig(
            base_url="http://local/v1",
            model="m",
            extra_body={"thinking": {"type": "disabled"}},
            min_request_interval_seconds=0.01,
        ),
        transport=httpx.MockTransport(llm_h),
    ) as llm:
        llm.complete([LLMMessage(role="user", content="hi")])

    with OpenAICompatEmbedder(
        EmbeddingConfig(
            base_url="http://local/v1",
            model="e",
            extra_body={"encoding_format": "float"},
            min_request_interval_seconds=0.01,
        ),
        transport=httpx.MockTransport(emb_h),
    ) as emb:
        emb.embed(["hello"])

    assert seen_llm[0]["thinking"] == {"type": "disabled"}
    assert seen_emb[0]["encoding_format"] == "float"
