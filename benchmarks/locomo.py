"""LoCoMo (Snap Research) benchmark runner for dream-mem."""

from __future__ import annotations

import argparse
import json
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

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
CATEGORY_NAMES: dict[int, str] = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
    5: "adversarial",
}
QA_SYSTEM_PROMPT = (
    "You are a helpful memory-grounded assistant answering questions about past conversations "
    "between two people. Be concise and accurate. If the information is not present in your "
    "available context or search results, explicitly state that it is not mentioned."
)


def parse_locomo_datetime(raw: str | None) -> datetime:
    """Parse LoCoMo strings like '1:56 pm on 8 May, 2023' into timezone-aware UTC."""
    if not raw:
        return datetime(2023, 1, 1, tzinfo=UTC)
    text = raw.strip()
    for fmt in (
        "%I:%M %p on %d %B, %Y",
        "%I:%M %p on %d %b, %Y",
        "%H:%M on %d %B, %Y",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue
    return datetime(2023, 1, 1, tzinfo=UTC)


def extract_sessions(sample: dict[str, Any]) -> list[tuple[str, datetime, list[dict[str, Any]]]]:
    conv = sample.get("conversation") or {}
    sessions: list[tuple[int, str, datetime, list[dict[str, Any]]]] = []
    for key, val in conv.items():
        if key.startswith("session_") and key[8:].isdigit() and isinstance(val, list):
            num = int(key[8:])
            dt = parse_locomo_datetime(conv.get(f"session_{num}_date_time"))
            sessions.append((num, key, dt, val))
    sessions.sort(key=lambda item: item[0])
    return [(key, dt, turns) for _, key, dt, turns in sessions]


def select_stratified_qa(qa_list: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    by_cat: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in qa_list:
        cat = int(item.get("category") or 0)
        if cat in CATEGORY_NAMES and item.get("question"):
            by_cat[cat].append(item)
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


def _build_smoke_sample() -> dict[str, Any]:
    return {
        "sample_id": "smoke_0",
        "conversation": {
            "speaker_a": "Alice",
            "speaker_b": "Bob",
            "session_1_date_time": "10:00 am on 10 May, 2023",
            "session_1": [
                {"speaker": "Alice", "dia_id": "D1:1", "text": "I started learning Rust today."},
                {"speaker": "Bob", "dia_id": "D1:2", "text": "Nice! I prefer Go for servers."},
            ],
            "session_2_date_time": "3:00 pm on 15 June, 2023",
            "session_2": [
                {
                    "speaker": "Alice",
                    "dia_id": "D2:1",
                    "text": "I switched my project database to PostgreSQL.",
                },
            ],
        },
        "qa": [
            {
                "question": "What database did Alice switch to?",
                "answer": "PostgreSQL",
                "category": 4,
            },
            {
                "question": "When did Alice start learning Rust?",
                "answer": "10 May 2023",
                "category": 2,
            },
            {
                "question": "What is Alice's pet's name?",
                "answer": "",
                "adversarial_answer": "Not mentioned",
                "category": 5,
            },
        ],
    }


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
        if "database" in q:
            return ChatTurnResult(content="PostgreSQL", prompt_tokens=40, completion_tokens=5)
        if "rust" in q:
            return ChatTurnResult(content="10 May 2023", prompt_tokens=40, completion_tokens=5)
        return ChatTurnResult(
            content="Not mentioned in the conversation history.",
            prompt_tokens=40,
            completion_tokens=8,
        )


class _SmokeJudge:
    def complete(self, messages: list[LLMMessage], *, json_mode: bool = False) -> LLMResponse:
        return LLMResponse(
            content='{"pass": true, "reason": "smoke"}',
            prompt_tokens=20,
            completion_tokens=5,
        )

    def close(self) -> None:
        return None


def _ingest_sample(mem: DreamMem, scope: Scope, sessions: list[Any]) -> tuple[str, list[str]]:
    full_lines: list[str] = []
    chunks: list[str] = []
    for sess_key, dt, turns in sessions:
        date_str = dt.strftime("%Y-%m-%d %H:%M UTC")
        events: list[EpisodeEvent] = []
        sess_lines = [f"[{sess_key} | {date_str}]"]
        for seq, turn in enumerate(turns, start=1):
            speaker = str(turn.get("speaker") or "speaker")
            text = str(turn.get("text") or "").strip()
            if not text:
                continue
            line = f"{speaker}: {text}"
            sess_lines.append(line)
            events.append(EpisodeEvent(seq=seq, role="user", content=line))
        chunk = "\n".join(sess_lines)
        full_lines.append(chunk)
        chunks.append(chunk)
        if events:
            mem.log_episode(
                Episode(
                    scope=Scope(user_id=scope.user_id, session_id=sess_key),
                    created_at=dt,
                    events=events,
                )
            )
    return "\n\n".join(full_lines), chunks


def run_locomo(
    sample: dict[str, Any],
    qa_items: list[dict[str, Any]],
    arms: list[str],
    *,
    chat: Any,
    judge_llm: Any,
    dream_llm: Any = None,
    embedder: Embedder | None = None,
    run_dream: bool = True,
) -> BenchmarkReport:
    sessions = extract_sessions(sample)
    scope = Scope(user_id="locomo-user", session_id="eval")
    records: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}

    with tempfile.TemporaryDirectory() as tmp:
        cfg_fts = DreamMemConfig(storage=StorageConfig(db_path=Path(tmp) / "fts.db"))
        cfg_hyb = DreamMemConfig(storage=StorageConfig(db_path=Path(tmp) / "hyb.db"))
        with (
            DreamMem(cfg_fts, llm=dream_llm) as mem_fts,
            DreamMem(cfg_hyb, llm=dream_llm, embedder=embedder) as mem_hyb,
        ):
            history_text, chunks = _ingest_sample(mem_fts, scope, sessions)
            if "dream_mem_hybrid" in arms and embedder is not None:
                _ingest_sample(mem_hyb, scope, sessions)

            if run_dream and dream_llm is not None:
                if "dream_mem_fts" in arms:
                    mem_fts.dream(scope=Scope(user_id=scope.user_id))
                if "dream_mem_hybrid" in arms and embedder is not None:
                    mem_hyb.dream(scope=Scope(user_id=scope.user_id))

            chunk_vecs = (
                embedder.embed(chunks)
                if ("vector_rag" in arms and embedder is not None and chunks)
                else None
            )

            for item in qa_items:
                question = str(item["question"])
                cat_num = int(item.get("category") or 0)
                cat_name = CATEGORY_NAMES.get(cat_num, str(cat_num))
                is_abs = cat_num == 5
                gold = str(
                    item.get("adversarial_answer") if is_abs else item.get("answer") or ""
                ).strip() or ("Not mentioned" if is_abs else "")

                for arm in arms:
                    if arm == "no_memory":
                        res = run_no_memory(chat, QA_SYSTEM_PROMPT, question)
                    elif arm == "full_context":
                        res = run_full_context(chat, QA_SYSTEM_PROMPT, history_text, question)
                    elif arm == "vector_rag":
                        res = run_vector_rag(
                            chat,
                            QA_SYSTEM_PROMPT,
                            chunks,
                            chunk_vecs,
                            question,
                            embedder=embedder,
                        )
                    elif arm == "dream_mem_fts":
                        res = run_dream_mem_qa(chat, mem_fts, scope, QA_SYSTEM_PROMPT, question)
                    elif arm == "dream_mem_hybrid":
                        res = run_dream_mem_qa(chat, mem_hyb, scope, QA_SYSTEM_PROMPT, question)
                    else:
                        continue

                    passed, _reason, _jp, _jc = grade_answer(
                        judge_llm, question, gold, res.answer, is_abstention=is_abs
                    )
                    records[arm].append(
                        {
                            "category": cat_name,
                            "passed": passed,
                            "prompt_tokens": res.prompt_tokens,
                            "completion_tokens": res.completion_tokens,
                            "rounds": res.rounds,
                            "system_hash": res.system_hash,
                        }
                    )

    arm_metrics = [summarize_arm(arm, records[arm]) for arm in arms]
    return BenchmarkReport(
        suite="locomo",
        dataset=str(sample.get("sample_id") or "locomo10"),
        agent_model=str(getattr(chat, "model", "unknown")),
        judge_model=str(getattr(getattr(judge_llm, "config", None), "model", "stub")),
        embed_model=str(getattr(getattr(embedder, "config", None), "model", "")),
        arms=arm_metrics,
        notes=[f"sessions={len(sessions)}", f"qa_count={len(qa_items)}"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LoCoMo benchmark on dream-mem.")
    parser.add_argument("--smoke", action="store_true", help="Offline smoke test (0 API cost).")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument(
        "--arms",
        default="no_memory,full_context,vector_rag,dream_mem_fts,dream_mem_hybrid",
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--embed-model", default=None)
    parser.add_argument("--pace", type=float, default=0.0)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/locomo_live.json"))
    args = parser.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    if args.smoke:
        sample = _build_smoke_sample()
        report = run_locomo(
            sample,
            sample["qa"],
            [a for a in arms if a != "dream_mem_hybrid"],
            chat=_SmokeChat(),
            judge_llm=_SmokeJudge(),
            run_dream=False,
        )
        save_report(report, args.output)
        print(f"LoCoMo smoke OK -> {args.output}")
        return

    ds_path = args.dataset or ensure_dataset(LOCOMO_URL, "locomo10.json")
    data = json.loads(ds_path.read_text(encoding="utf-8"))
    sample = data[args.sample_index]
    qa_items = select_stratified_qa(sample.get("qa") or [], args.limit)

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
    else:
        arms = [a for a in arms if a != "dream_mem_hybrid"]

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
            report = run_locomo(
                sample,
                qa_items,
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
    print(f"Saved LoCoMo report to {args.output}")
    for m in report.arms:
        print(
            f"  {m.arm}: {m.accuracy_pct}% ({m.passed}/{m.total}), "
            f"mean_prompt={m.mean_prompt_tokens}, tok/pass={m.tokens_per_passed}"
        )


if __name__ == "__main__":
    main()
