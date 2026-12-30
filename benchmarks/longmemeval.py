"""LongMemEval (ICLR) benchmark runner for dream-mem."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks.common import (  # noqa: E402
    BenchmarkReport,
    ChatTurnResult,
    EvalChatClient,
    disable_thinking_extra_body,
    ensure_dataset,
    grade_answer,
    resolve_endpoint,
    run_dream_mem_qa,
    run_full_context,
    run_no_memory,
    run_vector_rag,
    save_report,
    summarize_arm,
)
from dream_mem import (  # noqa: E402
    DreamMem,
    DreamMemConfig,
    EmbeddingConfig,
    Episode,
    EpisodeEvent,
    LLMConfig,
    LLMMessage,
    LLMResponse,
    OpenAICompatEmbedder,
    OpenAICompatLLM,
    Scope,
    StorageConfig,
)
from dream_mem.llm.embeddings import Embedder  # noqa: E402

LONGMEMEVAL_ORACLE_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/"
    "resolve/main/longmemeval_oracle.json"
)
_WEEKDAY_RE = re.compile(r"\([A-Za-z]{3,9}\)\s*")
QA_SYSTEM_PROMPT = (
    "You are a helpful personal assistant answering questions from a user's past conversation "
    "history. Use the most recent facts when preferences or states changed over time. "
    "If the requested information is absent from the history, explicitly state that you do "
    "not have that information."
)


def parse_lme_datetime(raw: str | None) -> datetime:
    """Parse LongMemEval timestamps like '2023/05/20 (Sat) 02:21' into UTC."""
    if not raw:
        return datetime(2023, 1, 1, tzinfo=UTC)
    cleaned = _WEEKDAY_RE.sub("", raw.strip())
    for fmt in ("%Y/%m/%d %H:%M", "%Y/%m/%d", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return datetime(2023, 1, 1, tzinfo=UTC)


def category_of(item: dict[str, Any]) -> str:
    qid = str(item.get("question_id") or "")
    if qid.endswith("_abs"):
        return "abstention"
    return str(item.get("question_type") or "unknown")


def select_stratified(items: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_cat[category_of(item)].append(item)
    picked: list[dict[str, Any]] = []
    idx = 0
    while len(picked) < limit:
        added = False
        for cat in sorted(by_cat):
            bucket = by_cat[cat]
            if idx < len(bucket):
                picked.append(bucket[idx])
                added = True
                if len(picked) >= limit:
                    break
        if not added:
            break
        idx += 1
    return picked


def _build_smoke_items() -> list[dict[str, Any]]:
    return [
        {
            "question_id": "lme_smoke_ku",
            "question_type": "knowledge-update",
            "question": "Where do I live now?",
            "question_date": "2024/05/10 (Fri) 10:00",
            "answer": "Seattle",
            "haystack_session_ids": ["s1", "s2"],
            "haystack_dates": ["2024/01/05 (Fri) 09:00", "2024/04/20 (Sat) 12:00"],
            "haystack_sessions": [
                [{"role": "user", "content": "I live in Austin."}],
                [{"role": "user", "content": "I moved to Seattle last week."}],
            ],
        },
        {
            "question_id": "lme_smoke_abs",
            "question_type": "single-session-user",
            "question": "What is my favorite brand of guitar?",
            "question_date": "2024/05/10 (Fri) 10:00",
            "answer": "I don't have that information.",
            "haystack_session_ids": ["s1"],
            "haystack_dates": ["2024/01/05 (Fri) 09:00"],
            "haystack_sessions": [
                [{"role": "user", "content": "I started running in the mornings."}],
            ],
        },
    ]


class _SmokeChat:
    model = "smoke-stub"

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> ChatTurnResult:
        q = str(messages[-1].get("content") or "").lower()
        if "live now" in q:
            return ChatTurnResult(content="Seattle", prompt_tokens=30, completion_tokens=4)
        return ChatTurnResult(
            content="I do not have that information in your history.",
            prompt_tokens=30,
            completion_tokens=8,
        )


class _SmokeJudge:
    def complete(self, messages: list[LLMMessage], *, json_mode: bool = False) -> LLMResponse:
        return LLMResponse(
            content='{"pass": true, "reason": "smoke"}',
            prompt_tokens=15,
            completion_tokens=4,
        )

    def close(self) -> None:
        return None


def _ingest_haystack(mem: DreamMem, scope: Scope, item: dict[str, Any]) -> tuple[str, list[str]]:
    sessions = item.get("haystack_sessions") or []
    dates = item.get("haystack_dates") or []
    sess_ids = item.get("haystack_session_ids") or []
    full_blocks: list[str] = []
    chunks: list[str] = []
    for idx, turns in enumerate(sessions):
        raw_dt = dates[idx] if idx < len(dates) else None
        dt = parse_lme_datetime(raw_dt)
        sid = str(sess_ids[idx] if idx < len(sess_ids) else f"h-{idx}")
        date_str = dt.strftime("%Y-%m-%d %H:%M UTC")
        events: list[EpisodeEvent] = []
        lines = [f"[{sid} | {date_str}]"]
        for seq, turn in enumerate(turns, start=1):
            role = "assistant" if turn.get("role") == "assistant" else "user"
            content = str(turn.get("content") or "").strip()
            if not content:
                continue
            lines.append(f"{role}: {content}")
            events.append(EpisodeEvent(seq=seq, role=role, content=content))
        block = "\n".join(lines)
        full_blocks.append(block)
        chunks.append(block)
        if events:
            mem.log_episode(
                Episode(
                    scope=Scope(user_id=scope.user_id, session_id=sid),
                    created_at=dt,
                    events=events,
                )
            )
    return "\n\n".join(full_blocks), chunks


def run_longmemeval(
    items: list[dict[str, Any]],
    arms: list[str],
    *,
    chat: Any,
    judge_llm: Any,
    dream_llm: Any = None,
    embedder: Embedder | None = None,
    run_dream: bool = True,
) -> BenchmarkReport:
    records: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}

    for idx, item in enumerate(items):
        qid = str(item.get("question_id") or f"q{idx}")
        cat = category_of(item)
        is_abs = qid.endswith("_abs")
        question = str(item.get("question") or "")
        q_date = str(item.get("question_date") or "")
        prompt_q = f"(Current date: {q_date}) {question}" if q_date else question
        gold = str(item.get("answer") or "")
        scope = Scope(user_id=f"lme-u-{idx}", session_id="eval")

        with tempfile.TemporaryDirectory() as tmp:
            cfg = DreamMemConfig(storage=StorageConfig(db_path=Path(tmp) / "lme.db"))
            with DreamMem(cfg, llm=dream_llm) as mem:
                history_text, chunks = _ingest_haystack(mem, scope, item)
                if run_dream and dream_llm is not None and "dream_mem_fts" in arms:
                    mem.dream(scope=Scope(user_id=scope.user_id))
                chunk_vecs = (
                    embedder.embed(chunks)
                    if ("vector_rag" in arms and embedder is not None and chunks)
                    else None
                )

                for arm in arms:
                    if arm == "no_memory":
                        res = run_no_memory(chat, QA_SYSTEM_PROMPT, prompt_q)
                    elif arm == "full_context":
                        res = run_full_context(chat, QA_SYSTEM_PROMPT, history_text, prompt_q)
                    elif arm == "vector_rag":
                        res = run_vector_rag(
                            chat,
                            QA_SYSTEM_PROMPT,
                            chunks,
                            chunk_vecs,
                            prompt_q,
                            embedder=embedder,
                        )
                    elif arm == "dream_mem_fts":
                        res = run_dream_mem_qa(chat, mem, scope, QA_SYSTEM_PROMPT, prompt_q)
                    else:
                        continue

                    passed, _reason, _jp, _jc = grade_answer(
                        judge_llm, question, gold, res.answer, is_abstention=is_abs
                    )
                    records[arm].append(
                        {
                            "category": cat,
                            "passed": passed,
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "rounds": res.rounds,
                            "system_hash": res.system_hash,
                        }
                    )

    arm_metrics = [summarize_arm(arm, records[arm]) for arm in arms]
    return BenchmarkReport(
        suite="longmemeval",
        dataset="longmemeval_oracle",
        agent_model=str(getattr(chat, "model", "unknown")),
        judge_model=str(getattr(getattr(judge_llm, "config", None), "model", "stub")),
        embed_model=str(getattr(getattr(embedder, "config", None), "model", "")),
        arms=arm_metrics,
        notes=[f"qa_count={len(items)}"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LongMemEval benchmark on dream-mem.")
    parser.add_argument("--smoke", action="store_true", help="Offline smoke test (0 API cost).")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=18)
    parser.add_argument("--arms", default="no_memory,full_context,vector_rag,dream_mem_fts")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--embed-model", default=None)
    parser.add_argument("--pace", type=float, default=0.0)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/results/longmemeval_live.json")
    )
    args = parser.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    if args.smoke:
        report = run_longmemeval(
            _build_smoke_items(),
            arms,
            chat=_SmokeChat(),
            judge_llm=_SmokeJudge(),
            run_dream=False,
        )
        save_report(report, args.output)
        print(f"LongMemEval smoke OK -> {args.output}")
        return

    ds_path = args.dataset or ensure_dataset(LONGMEMEVAL_ORACLE_URL, "longmemeval_oracle.json")
    data = json.loads(ds_path.read_text(encoding="utf-8"))
    items = select_stratified(data, args.limit)

    url, key = resolve_endpoint(args.base_url, args.api_key)
    extra_body = disable_thinking_extra_body() if args.disable_thinking else None
    judge_model_name = args.judge_model or args.model

    embedder: Embedder | None = None
    if args.embed_model:
        embedder = OpenAICompatEmbedder(
            EmbeddingConfig(
                base_url=url,
                api_key=key or None,
                model=args.embed_model,
                min_request_interval_seconds=args.pace,
            )
        )

    with (
        EvalChatClient(
            base_url=url,
            api_key=key,
            model=args.model,
            min_request_interval_seconds=args.pace,
            extra_body=extra_body,
        ) as chat,
        OpenAICompatLLM(
            LLMConfig(
                base_url=url,
                api_key=key or None,
                model=args.model,
                temperature=0.0,
                timeout_seconds=120.0,
                max_retries=3,
                extra_body=extra_body,
                min_request_interval_seconds=args.pace,
            )
        ) as dream_llm,
        OpenAICompatLLM(
            LLMConfig(
                base_url=url,
                api_key=key or None,
                model=judge_model_name,
                temperature=0.0,
                timeout_seconds=90.0,
                max_retries=3,
                extra_body=extra_body,
                min_request_interval_seconds=args.pace,
            )
        ) as judge_llm,
    ):
        try:
            report = run_longmemeval(
                items,
                arms,
                chat=chat,
                judge_llm=judge_llm,
                dream_llm=dream_llm,
                embedder=embedder,
            )
        finally:
            if embedder is not None:
                embedder.close()

    save_report(report, args.output)
    print(f"Saved LongMemEval report to {args.output}")
    for m in report.arms:
        print(
            f"  {m.arm}: {m.accuracy_pct}% ({m.passed}/{m.total}), "
            f"mean_prompt={m.mean_prompt_tokens}, tok/pass={m.tokens_per_passed}"
        )


if __name__ == "__main__":
    main()
