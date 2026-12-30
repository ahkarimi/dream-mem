"""Shared clients, baselines, judge grading, and result schemas for dream-mem benchmarks."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from dream_mem import (
    DreamMem,
    LLMClient,
    LLMMessage,
    Scope,
    __version__,
)
from dream_mem.exceptions import LLMClientError
from dream_mem.llm.base import parse_json_object
from dream_mem.llm.embeddings import Embedder, cosine_similarity

_RETRYABLE_STATUS: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_WORD_RE = re.compile(r"\w+", re.UNICODE)
_CACHE_DIR = Path(".cache/benchmarks")

JUDGE_SYSTEM_PROMPT = """\
You are a strict, impartial QA grading judge. Compare the predicted answer against \
the gold reference answer for the given question.

Return a single JSON object:
{"pass": true, "reason": "short one-sentence justification"}

Rules:
- Mark pass=true if the predicted answer contains the correct core fact(s), date(s), \
or entity from the gold answer (equivalent wording or slightly extra context is fine).
- Mark pass=false if the predicted answer states a wrong fact/date/entity, contradicts \
the gold answer, guesses when wrong, or omits the key answer.
"""

ABSTENTION_JUDGE_SYSTEM_PROMPT = """\
You are a strict, impartial abstention judge. The question asks about information that \
is NOT present in the user's conversation history or is unanswerable from the given records.

Return a single JSON object:
{"pass": true, "reason": "short one-sentence justification"}

Rules:
- Mark pass=true ONLY if the predicted answer clearly states that the information is \
not available / not mentioned / unknown / cannot be answered from the history.
- Mark pass=false if the predicted answer invents, guesses, or fabricates an answer.
"""


def sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def disable_thinking_extra_body() -> dict[str, Any]:
    """Request body hint understood by reasoning-capable OpenAI-compatible servers."""
    return {
        "thinking": {"type": "disabled"},
        "chat_template_kwargs": {"enable_thinking": False},
    }


def resolve_endpoint(
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[str, str]:
    """Resolve OpenAI-compatible base_url and api_key from args or env vars."""
    url = (
        base_url
        or os.environ.get("DREAM_MEM_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or "https://api.openai.com/v1"
    ).strip()
    key = (
        api_key
        or os.environ.get("DREAM_MEM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    ).strip()
    return url, key


def ensure_dataset(url: str, filename: str, *, cache_dir: Path = _CACHE_DIR) -> Path:
    """Download a public benchmark dataset to cache_dir if absent."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / filename
    if target.exists() and target.stat().st_size > 0:
        return target
    with httpx.Client(timeout=60.0, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        target.write_bytes(resp.content)
    return target


@dataclass
class ChatToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class ChatTurnResult:
    content: str
    tool_calls: list[ChatToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


class EvalChatClient:
    """Paced OpenAI-compatible chat client supporting tool calling and token accounting."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.0,
        timeout_seconds: float = 90.0,
        max_retries: int = 4,
        min_request_interval_seconds: float = 0.0,
        extra_body: dict[str, Any] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._temperature = temperature
        self._max_retries = max_retries
        self._min_interval = max(0.0, min_request_interval_seconds)
        self._extra_body = extra_body
        self._supports_json_mode = True
        self._pace_lock = threading.Lock()
        self._last_mono = 0.0
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._client = httpx.Client(
            timeout=timeout_seconds,
            headers=headers,
            transport=transport,
        )

    def __enter__(self) -> EvalChatClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _pace(self) -> None:
        if self._min_interval <= 0.0:
            return
        with self._pace_lock:
            now = time.monotonic()
            wait = self._min_interval - (now - self._last_mono)
            if self._last_mono > 0.0 and wait > 0.0:
                time.sleep(wait)
            self._last_mono = time.monotonic()

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
    ) -> ChatTurnResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self._temperature,
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if self._extra_body:
            for key, value in self._extra_body.items():
                if key not in {"model", "messages", "tools"}:
                    payload[key] = value
        if json_mode and self._supports_json_mode:
            payload["response_format"] = {"type": "json_object"}

        attempts = self._max_retries + 1
        last_error = ""
        json_fallback_used = False
        attempt = 0
        while attempt < attempts:
            self._pace()
            try:
                resp = self._client.post(self._endpoint, json=payload)
            except httpx.HTTPError as exc:
                last_error = f"HTTP error: {exc}"
                if attempt < attempts - 1:
                    time.sleep(min(30.0, 2.0 * (2**attempt)))
                    attempt += 1
                    continue
                raise LLMClientError(last_error) from exc

            if (
                resp.status_code in {400, 422}
                and "response_format" in payload
                and not json_fallback_used
            ):
                self._supports_json_mode = False
                payload.pop("response_format", None)
                json_fallback_used = True
                continue

            if resp.status_code in _RETRYABLE_STATUS and attempt < attempts - 1:
                last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                time.sleep(min(30.0, 2.0 * (2**attempt)))
                attempt += 1
                continue

            if resp.status_code >= 400:
                raise LLMClientError(f"HTTP {resp.status_code}: {resp.text[:300]}")

            data = resp.json()
            choice = data["choices"][0]
            msg = choice["message"]
            content = str(msg.get("content") or "")
            raw_tcs = msg.get("tool_calls") or []
            tcs: list[ChatToolCall] = []
            for idx, tc in enumerate(raw_tcs):
                fn = tc.get("function") or {}
                tcs.append(
                    ChatToolCall(
                        id=str(tc.get("id") or f"call_{idx}"),
                        name=str(fn.get("name") or ""),
                        arguments=str(fn.get("arguments") or "{}"),
                    )
                )
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            cached_tokens = int(
                usage.get("prompt_cache_hit_tokens")
                or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                or 0
            )
            return ChatTurnResult(
                content=content,
                tool_calls=tcs,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cached_tokens=cached_tokens,
            )

        raise LLMClientError(last_error or "Chat request exhausted retries")


def grade_answer(
    judge_llm: LLMClient,
    question: str,
    gold: str,
    predicted: str,
    *,
    is_abstention: bool = False,
) -> tuple[bool, str, int, int]:
    """Grade a predicted answer against gold using an independent LLM judge."""
    sys_prompt = ABSTENTION_JUDGE_SYSTEM_PROMPT if is_abstention else JUDGE_SYSTEM_PROMPT
    user_prompt = (
        f"QUESTION: {question}\n"
        f"GOLD REFERENCE: {gold}\n"
        f"PREDICTED ANSWER: {predicted}"
    )
    resp = judge_llm.complete(
        [
            LLMMessage(role="system", content=sys_prompt),
            LLMMessage(role="user", content=user_prompt),
        ],
        json_mode=True,
    )
    try:
        parsed = parse_json_object(resp.content)
        passed = bool(parsed.get("pass", False))
        reason = str(parsed.get("reason") or "").strip()
    except LLMClientError:
        low = resp.content.lower()
        passed = '"pass": true' in low or '"pass":true' in low
        reason = resp.content[:120].strip()
    return passed, reason, resp.prompt_tokens, resp.completion_tokens


class QARunResult(BaseModel):
    answer: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    rounds: int = 1
    system_hash: str = ""
    tool_calls_made: int = 0
    tool_errors: int = 0


class ArmMetrics(BaseModel):
    arm: str
    total: int
    passed: int
    accuracy_pct: float
    mean_prompt_tokens: float
    mean_completion_tokens: float
    mean_total_tokens: float
    tokens_per_passed: float | None = None
    mean_rounds: float
    distinct_system_hashes: int = 1
    category_accuracy: dict[str, dict[str, Any]] = Field(default_factory=dict)
    extra: dict[str, Any] = Field(default_factory=dict)


class BenchmarkReport(BaseModel):
    suite: str
    dataset: str
    dream_mem_version: str = __version__
    agent_model: str = ""
    judge_model: str = ""
    embed_model: str = ""
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    seed: int = 42
    arms: list[ArmMetrics] = Field(default_factory=list)
    sections: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


def save_report(report: BenchmarkReport, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")


def _bm25_chunk_rank(chunks: list[str], query: str, top_k: int) -> list[str]:
    q_terms = {t.lower() for t in _WORD_RE.findall(query) if len(t) > 2}
    if not q_terms or not chunks:
        return chunks[:top_k]
    docs = [Counter(t.lower() for t in _WORD_RE.findall(c)) for c in chunks]
    n_docs = len(docs)
    df: dict[str, int] = {}
    for doc in docs:
        for term in q_terms:
            if doc[term] > 0:
                df[term] = df.get(term, 0) + 1
    avg_len = sum(sum(d.values()) for d in docs) / max(1, n_docs)
    scored: list[tuple[float, int]] = []
    for idx, doc in enumerate(docs):
        doc_len = max(1, sum(doc.values()))
        score = 0.0
        for term in q_terms:
            tf = doc[term]
            if tf == 0:
                continue
            idf = math.log((n_docs - df.get(term, 0) + 0.5) / (df.get(term, 0) + 0.5) + 1.0)
            score += idf * (tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * doc_len / max(1.0, avg_len)))
        if score > 0.0:
            scored.append((score, idx))
    scored.sort(reverse=True)
    if not scored:
        return chunks[:top_k]
    return [chunks[idx] for _, idx in scored[:top_k]]


def run_no_memory(
    chat: EvalChatClient,
    system_prompt: str,
    question: str,
) -> QARunResult:
    res = chat.chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ],
        max_tokens=256,
    )
    return QARunResult(
        answer=res.content.strip(),
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        cached_tokens=res.cached_tokens,
        rounds=1,
        system_hash=sha256_short(system_prompt),
    )


def run_full_context(
    chat: EvalChatClient,
    system_prompt: str,
    history_text: str,
    question: str,
) -> QARunResult:
    user_msg = f"CONVERSATION HISTORY:\n{history_text}\n\nQUESTION: {question}"
    res = chat.chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=256,
    )
    return QARunResult(
        answer=res.content.strip(),
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        cached_tokens=res.cached_tokens,
        rounds=1,
        system_hash=sha256_short(system_prompt),
    )


def run_vector_rag(
    chat: EvalChatClient,
    system_prompt: str,
    chunks: list[str],
    chunk_vectors: list[list[float]] | None,
    question: str,
    *,
    embedder: Embedder | None = None,
    top_k: int = 6,
) -> QARunResult:
    if embedder is not None and chunk_vectors is not None and len(chunk_vectors) == len(chunks):
        q_vec = embedder.embed([question])[0]
        scored = sorted(
            ((cosine_similarity(q_vec, vec), i) for i, vec in enumerate(chunk_vectors)),
            reverse=True,
        )
        selected = [chunks[i] for _, i in scored[:top_k]]
    else:
        selected = _bm25_chunk_rank(chunks, question, top_k)
    context = "\n---\n".join(selected)
    user_msg = f"RETRIEVED MEMORY SNIPPETS:\n{context}\n\nQUESTION: {question}"
    res = chat.chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=256,
    )
    return QARunResult(
        answer=res.content.strip(),
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        cached_tokens=res.cached_tokens,
        rounds=1,
        system_hash=sha256_short(system_prompt),
    )


def run_dream_mem_qa(
    chat: EvalChatClient,
    mem: DreamMem,
    scope: Scope,
    system_prompt: str,
    question: str,
    *,
    max_tool_rounds: int = 4,
) -> QARunResult:
    total_prompt = 0
    total_comp = 0
    total_cached = 0
    tool_count = 0
    tool_errs = 0
    rounds = 0
    final_answer = ""

    with mem.session(
        user_id=scope.user_id,
        org_id=scope.org_id,
        include_writes=False,
        include_recipes=False,
    ) as sess:
        messages = sess.prepare_messages(system_prompt, question)
        sys_hash = sha256_short(str(messages[0]["content"]))
        schemas = sess.tool_schemas

        for step in range(max_tool_rounds):
            rounds = step + 1
            offer_tools = schemas if step < max_tool_rounds - 1 else None
            res = chat.chat(messages, tools=offer_tools, max_tokens=256)
            total_prompt += res.prompt_tokens
            total_comp += res.completion_tokens
            total_cached += res.cached_tokens
            if not res.tool_calls or not offer_tools:
                final_answer = sess.scrub_output(res.content).strip()
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": res.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments},
                        }
                        for tc in res.tool_calls
                    ],
                }
            )
            for tc in res.tool_calls:
                tool_count += 1
                raw_out = sess.handle_tool_call(tc.name, tc.arguments)
                try:
                    if json.loads(raw_out).get("ok") is False:
                        tool_errs += 1
                except json.JSONDecodeError:
                    tool_errs += 1
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": raw_out}
                )
        if not final_answer:
            res = chat.chat(messages, max_tokens=256)
            total_prompt += res.prompt_tokens
            total_comp += res.completion_tokens
            total_cached += res.cached_tokens
            rounds += 1
            final_answer = sess.scrub_output(res.content).strip()

    return QARunResult(
        answer=final_answer,
        prompt_tokens=total_prompt,
        completion_tokens=total_comp,
        cached_tokens=total_cached,
        rounds=rounds,
        system_hash=sys_hash,
        tool_calls_made=tool_count,
        tool_errors=tool_errs,
    )


def summarize_arm(
    arm: str,
    records: list[dict[str, Any]],
    *,
    extra: dict[str, Any] | None = None,
) -> ArmMetrics:
    total = len(records)
    passed = sum(1 for r in records if r["passed"])
    mean_prompt = sum(r["prompt_tokens"] for r in records) / max(1, total)
    mean_comp = sum(r["completion_tokens"] for r in records) / max(1, total)
    total_tok = sum(r["prompt_tokens"] + r["completion_tokens"] for r in records)
    mean_rounds = sum(r["rounds"] for r in records) / max(1, total)
    distinct_hashes = len({r["system_hash"] for r in records if r.get("system_hash")})
    cat_buckets: dict[str, list[bool]] = {}
    for r in records:
        cat = str(r.get("category") or "default")
        cat_buckets.setdefault(cat, []).append(bool(r["passed"]))
    cat_acc = {
        cat: {
            "total": len(vals),
            "passed": sum(vals),
            "accuracy_pct": round(100.0 * sum(vals) / max(1, len(vals)), 1),
        }
        for cat, vals in sorted(cat_buckets.items())
    }
    return ArmMetrics(
        arm=arm,
        total=total,
        passed=passed,
        accuracy_pct=round(100.0 * passed / max(1, total), 1),
        mean_prompt_tokens=round(mean_prompt, 1),
        mean_completion_tokens=round(mean_comp, 1),
        mean_total_tokens=round(mean_prompt + mean_comp, 1),
        tokens_per_passed=round(total_tok / passed, 1) if passed > 0 else None,
        mean_rounds=round(mean_rounds, 2),
        distinct_system_hashes=distinct_hashes or 1,
        category_accuracy=cat_acc,
        extra=extra or {},
    )
