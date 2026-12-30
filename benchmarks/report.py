"""Render Markdown benchmark tables from benchmarks/results/*.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _fmt_num(val: float | int | None) -> str:
    if val is None:
        return "—"
    if isinstance(val, int):
        return f"{val:,}"
    return f"{val:,.1f}"


def render_report_markdown(data: dict[str, Any]) -> str:
    lines: list[str] = []
    suite = data.get("suite", "unknown")
    dataset = data.get("dataset", "")
    lines.append(f"### `{suite}` ({dataset})")
    meta: list[str] = []
    if data.get("agent_model"):
        meta.append(f"Agent: `{data['agent_model']}`")
    if data.get("judge_model"):
        meta.append(f"Judge: `{data['judge_model']}`")
    if data.get("embed_model"):
        meta.append(f"Embedder: `{data['embed_model']}`")
    if meta:
        lines.append(" · ".join(meta))
    lines.append("")

    arms = data.get("arms") or []
    if arms:
        has_far = any("misroute_far_pct" in (a.get("extra") or {}) for a in arms)
        if has_far:
            lines.append(
                "| Arm | Overall % | Workflow % | Trap % | Misroute FAR % | "
                "Mean Tok | Tok / Pass | Rounds | Sys Hashes |"
            )
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for a in arms:
                cats = a.get("category_accuracy") or {}
                wf = cats.get("workflow", {}).get("accuracy_pct")
                trap = cats.get("trap", {}).get("accuracy_pct")
                far = (a.get("extra") or {}).get("misroute_far_pct")
                lines.append(
                    f"| `{a['arm']}` | {a['accuracy_pct']:.1f}% ({a['passed']}/{a['total']}) | "
                    f"{_fmt_num(wf)}% | {_fmt_num(trap)}% | {_fmt_num(far)}% | "
                    f"{_fmt_num(a['mean_total_tokens'])} | {_fmt_num(a['tokens_per_passed'])} | "
                    f"{a['mean_rounds']:.2f} | {a['distinct_system_hashes']} |"
                )
        else:
            lines.append(
                "| Arm | Pass % | Mean Prompt Tok | Mean Total Tok | Tok / Pass | "
                "Rounds | Sys Hashes |"
            )
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for a in arms:
                lines.append(
                    f"| `{a['arm']}` | {a['accuracy_pct']:.1f}% ({a['passed']}/{a['total']}) | "
                    f"{_fmt_num(a['mean_prompt_tokens'])} | {_fmt_num(a['mean_total_tokens'])} | "
                    f"{_fmt_num(a['tokens_per_passed'])} | {a['mean_rounds']:.2f} | "
                    f"{a['distinct_system_hashes']} |"
                )
        lines.append("")

        all_cats = sorted({c for a in arms for c in (a.get("category_accuracy") or {})})
        if all_cats and not has_far:
            header = "| Arm | " + " | ".join(all_cats) + " |"
            sep = "| --- | " + " | ".join("---:" for _ in all_cats) + " |"
            lines.append(header)
            lines.append(sep)
            for a in arms:
                cats = a.get("category_accuracy") or {}
                vals = [
                    f"{cats[c]['accuracy_pct']:.1f}%" if c in cats else "—"
                    for c in all_cats
                ]
                lines.append(f"| `{a['arm']}` | " + " | ".join(vals) + " |")
            lines.append("")

    sections = data.get("sections") or {}
    if "prefix_cache_audit" in sections:
        pc = sections["prefix_cache_audit"]
        lines.append("#### Prefix-Cache Invariance Audit (10 users × 4 turns)")
        lines.append(
            f"- Naive system-prompt injection: **{pc['naive_distinct_system_hashes']}** distinct "
            f"hashes (**{pc['naive_cacheable_pct']}%** cross-user cacheable)"
        )
        lines.append(
            f"- `dream-mem` `MemorySession`: **{pc['dream_mem_distinct_system_hashes']}** distinct "
            f"hash (**{pc['dream_mem_cacheable_pct']}%** cross-user cacheable, "
            f"frozen snapshot intact **{pc['frozen_snapshot_intact']}**)"
        )
        lines.append("")

    if "security_and_governance" in sections:
        sg = sections["security_and_governance"]
        lines.append(
            f"#### Security & Governance Scorecard: "
            f"**{sg['total_passed']}/{sg['total_probes']} ({sg['pass_rate_pct']}%)**"
        )
        lines.append("| Category | Passed | Total |")
        lines.append("| --- | ---: | ---: |")
        for cat, vals in (sg.get("categories") or {}).items():
            lines.append(f"| `{cat}` | {vals['passed']} | {vals['total']} |")
        lines.append("")

    if "scale_microbench" in sections:
        sc = sections["scale_microbench"]
        lines.append(
            f"#### SQLite + FTS5 Scale ({sc['episodes']:,} episodes · "
            f"{sc['derived_files']:,} derived files · {sc['active_recipes']:,} active recipes)"
        )
        lines.append(
            f"- On-disk DB size: **{sc['db_size_mb']} MB** · Turn-1 menu: "
            f"**{sc['turn1_context_chars']:,} chars** (~{sc['turn1_context_approx_tokens']:,} tok)"
        )
        lines.append("| Operation | p50 (ms) | p95 (ms) | p99 (ms) |")
        lines.append("| --- | ---: | ---: | ---: |")
        for key, label in [
            ("load_recipe_cached", "`load_recipe()` (TTL cache)"),
            ("build_turn_context_cached", "`build_turn_context()` (cached)"),
            ("fts5_search_hydrated", "`search()` (FTS5 + `after='30d'` + window)"),
        ]:
            m = sc[key]
            lines.append(f"| {label} | {m['p50_ms']:.3f} | {m['p95_ms']:.3f} | {m['p99_ms']:.3f} |")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render benchmark JSON results to Markdown.")
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        default=[],
        help="Result JSON files (defaults to benchmarks/results/*.json).",
    )
    args = parser.parse_args()
    targets = args.paths or sorted(Path("benchmarks/results").glob("*.json"))
    for path in targets:
        data = json.loads(path.read_text(encoding="utf-8"))
        print(render_report_markdown(data))


if __name__ == "__main__":
    main()
