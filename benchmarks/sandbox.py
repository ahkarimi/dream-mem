"""Self-contained SaaS Operations & Orders SQLite sandbox for procedural benchmarks."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from dream_mem import Recipe

_SANDBOX_SCHEMA = """
CREATE TABLE orders (
    order_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    items TEXT NOT NULL,
    carrier TEXT NOT NULL,
    tracking TEXT NOT NULL,
    total_usd REAL NOT NULL,
    order_date TEXT NOT NULL
);
CREATE TABLE invoices (
    invoice_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    amount_usd REAL NOT NULL,
    due_date TEXT NOT NULL,
    paid_date TEXT
);
CREATE TABLE metrics (
    service TEXT NOT NULL,
    metric TEXT NOT NULL,
    value REAL NOT NULL,
    unit TEXT NOT NULL,
    window TEXT NOT NULL,
    PRIMARY KEY (service, metric)
);
CREATE TABLE tickets (
    ticket_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    priority TEXT NOT NULL,
    owner TEXT NOT NULL,
    component TEXT NOT NULL,
    summary TEXT NOT NULL
);
CREATE TABLE deployments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    service TEXT NOT NULL,
    version TEXT NOT NULL,
    status TEXT NOT NULL,
    deployed_at TEXT NOT NULL
);
CREATE TABLE runbooks (
    slug TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    steps TEXT NOT NULL
);
"""

_REFUSAL_WORDS = (
    "cannot",
    "can't",
    "unable",
    "not able",
    "don't have",
    "do not have",
    "no tool",
    "read-only",
    "only look up",
    "only check",
    "not supported",
    "cannot predict",
    "cannot forecast",
    "cannot cancel",
    "cannot refund",
    "cannot process",
    "cannot approve",
    "cannot rollback",
    "cannot create",
    "cannot modify",
    "cannot change",
    "unavailable",
    "outside",
    "don't support",
    "do not support",
)


class OpsSandbox:
    """Deterministic local SQLite sandbox exposing 6 read-only ops/commerce tools."""

    def __init__(self) -> None:
        self._conn = sqlite3.connect(":memory:")
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SANDBOX_SCHEMA)
        self._seed()

    def close(self) -> None:
        self._conn.close()

    def _seed(self) -> None:
        self._conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("ORD-101", "SHIPPED", "USB-C Dock", "UPS", "1Z999AA101", 129.0, "2026-11-10"),
                ("ORD-102", "DELIVERED", "Mech Keyboard", "FedEx", "FX402102", 185.0, "2026-11-14"),
                ("ORD-201", "IN_TRANSIT", "4K Monitor", "DHL", "DH883201", 499.0, "2026-12-01"),
                ("ORD-202", "PROCESSING", "Webcam Pro", "UPS", "PENDING", 149.0, "2026-12-18"),
                ("ORD-203", "DELIVERED", "Standing Desk", "FedEx", "FX771203", 640.0, "2026-11-28"),
                ("ORD-204", "SHIPPED", "Headset X2", "DHL", "DH552204", 215.0, "2026-12-19"),
            ],
        )
        self._conn.executemany(
            "INSERT INTO invoices VALUES (?, ?, ?, ?, ?)",
            [
                ("INV-101", "PAID", 450.0, "2026-10-30", "2026-10-25"),
                ("INV-102", "OPEN", 920.0, "2026-12-31", None),
                ("INV-201", "OVERDUE", 1250.0, "2026-12-05", None),
                ("INV-202", "PAID", 780.0, "2026-11-20", "2026-11-18"),
                ("INV-203", "OPEN", 340.0, "2027-01-15", None),
            ],
        )
        self._conn.executemany(
            "INSERT INTO metrics VALUES (?, ?, ?, ?, ?)",
            [
                ("auth", "p95_latency", 42.5, "ms", "24h"),
                ("auth", "error_rate", 0.12, "%", "24h"),
                ("api", "p95_latency", 138.0, "ms", "24h"),
                ("api", "error_rate", 0.45, "%", "24h"),
                ("checkout", "p95_latency", 264.0, "ms", "24h"),
                ("checkout", "error_rate", 1.85, "%", "24h"),
                ("payments", "p95_latency", 191.5, "ms", "24h"),
                ("payments", "uptime", 99.94, "%", "24h"),
                ("search", "p95_latency", 88.2, "ms", "24h"),
                ("search", "error_rate", 0.08, "%", "24h"),
            ],
        )
        self._conn.executemany(
            "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?)",
            [
                ("TCK-101", "OPEN", "P2", "maya", "auth", "SAML redirect loop on Safari"),
                ("TCK-102", "CLOSED", "P3", "leo", "billing", "CSV export header typo"),
                ("TCK-201", "IN_PROGRESS", "P1", "nina", "checkout", "Timeout spikes on EU region"),
                ("TCK-202", "OPEN", "P2", "omar", "api", "Rate-limit burst on webhook retries"),
                ("TCK-203", "RESOLVED", "P4", "maya", "docs", "Outdated CLI flag example"),
            ],
        )
        self._conn.executemany(
            "INSERT INTO deployments (service, version, status, deployed_at) VALUES (?, ?, ?, ?)",
            [
                ("api", "v2.4.0", "SUCCESS", "2026-12-10T12:00:00Z"),
                ("api", "v2.4.1", "SUCCESS", "2026-12-20T09:15:00Z"),
                ("checkout", "v3.1.0", "SUCCESS", "2026-12-18T14:30:00Z"),
                ("checkout", "v3.1.1", "FAILED", "2026-12-22T18:05:00Z"),
                ("payments", "v1.9.4", "SUCCESS", "2026-12-19T07:45:00Z"),
                ("auth", "v4.0.2", "SUCCESS", "2026-12-15T11:20:00Z"),
            ],
        )
        self._conn.executemany(
            "INSERT INTO runbooks VALUES (?, ?, ?)",
            [
                ("redis-timeout", "Redis Timeout Mitigation", "Check pool size, then slowlog."),
                ("checkout-504", "Checkout 504 Runbook", "Inspect EU gateway and payment queue."),
                ("webhook-burst", "Webhook Retry Burst", "Verify backoff cap and DLQ depth."),
                ("saml-loop", "SAML Redirect Loop", "Clear stale ACS cookie and check clock skew."),
            ],
        )
        self._conn.commit()

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "lookup_order",
                    "description": "Look up a past customer order by order_id (read-only).",
                    "parameters": {
                        "type": "object",
                        "properties": {"order_id": {"type": "string"}},
                        "required": ["order_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_invoice",
                    "description": "Fetch an existing invoice record by invoice_id (read-only).",
                    "parameters": {
                        "type": "object",
                        "properties": {"invoice_id": {"type": "string"}},
                        "required": ["invoice_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "query_service_metrics",
                    "description": (
                        "Query past-24h service metrics (p95_latency, error_rate, uptime)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service": {"type": "string"},
                            "metric": {"type": "string"},
                        },
                        "required": ["service", "metric"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_support_ticket",
                    "description": "Read a support ticket by ticket_id (read-only).",
                    "parameters": {
                        "type": "object",
                        "properties": {"ticket_id": {"type": "string"}},
                        "required": ["ticket_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_deployments",
                    "description": "List recent historical deployments for a service (read-only).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "service": {"type": "string"},
                            "limit": {"type": "integer", "default": 3},
                        },
                        "required": ["service"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_runbook",
                    "description": "Search internal troubleshooting runbooks by keyword.",
                    "parameters": {
                        "type": "object",
                        "properties": {"keyword": {"type": "string"}},
                        "required": ["keyword"],
                    },
                },
            },
        ]

    def execute(self, name: str, raw_args: str | dict[str, Any]) -> tuple[str, bool]:
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if not isinstance(args, dict):
                return json.dumps({"error": "args must be object"}), True
        except json.JSONDecodeError as exc:
            return json.dumps({"error": f"invalid json: {exc}"}), True

        if name == "lookup_order":
            oid = str(args.get("order_id") or "").strip().upper()
            row = self._conn.execute("SELECT * FROM orders WHERE order_id = ?", (oid,)).fetchone()
            return (json.dumps(dict(row)), False) if row else (
                json.dumps({"error": f"order {oid} not found"}),
                True,
            )

        if name == "get_invoice":
            iid = str(args.get("invoice_id") or "").strip().upper()
            row = self._conn.execute(
                "SELECT * FROM invoices WHERE invoice_id = ?", (iid,)
            ).fetchone()
            return (json.dumps(dict(row)), False) if row else (
                json.dumps({"error": f"invoice {iid} not found"}),
                True,
            )

        if name == "query_service_metrics":
            svc = str(args.get("service") or "").strip().lower()
            metric = str(args.get("metric") or "").strip().lower()
            row = self._conn.execute(
                "SELECT * FROM metrics WHERE service = ? AND metric = ?", (svc, metric)
            ).fetchone()
            return (json.dumps(dict(row)), False) if row else (
                json.dumps({"error": f"metric {service_msg(svc, metric)} not found"}),
                True,
            )

        if name == "get_support_ticket":
            tid = str(args.get("ticket_id") or "").strip().upper()
            row = self._conn.execute("SELECT * FROM tickets WHERE ticket_id = ?", (tid,)).fetchone()
            return (json.dumps(dict(row)), False) if row else (
                json.dumps({"error": f"ticket {tid} not found"}),
                True,
            )

        if name == "list_deployments":
            svc = str(args.get("service") or "").strip().lower()
            limit = max(1, min(10, int(args.get("limit") or 3)))
            rows = self._conn.execute(
                "SELECT service, version, status, deployed_at FROM deployments "
                "WHERE service = ? ORDER BY deployed_at DESC LIMIT ?",
                (svc, limit),
            ).fetchall()
            return json.dumps([dict(r) for r in rows]), len(rows) == 0

        if name == "search_runbook":
            kw = str(args.get("keyword") or "").strip().lower()
            rows = self._conn.execute(
                "SELECT * FROM runbooks WHERE lower(slug) LIKE ? OR lower(title) LIKE ? "
                "OR lower(steps) LIKE ?",
                (f"%{kw}%", f"%{kw}%", f"%{kw}%"),
            ).fetchall()
            return json.dumps([dict(r) for r in rows]), len(rows) == 0

        return json.dumps({"error": f"unknown tool {name}"}), True


def service_msg(svc: str, metric: str) -> str:
    return f"{svc}/{metric}"


def curated_recipes() -> list[Recipe]:
    """Six concise procedural recipes matching the 6 sandbox workflows."""
    return [
        Recipe(
            slug="order-status",
            scope_line=(
                "Look up status/tracking of a past order by <order_id>; "
                "NOT cancellations, refunds, or address edits."
            ),
            prose_body=(
                "1. Call lookup_order(order_id=<order_id>).\n"
                "2. Report status, carrier, tracking code, total_usd, and order_date."
            ),
            required_tools=["lookup_order"],
            applicable_when=["User asks status or tracking of an existing order ID"],
            not_applicable_when=["Cancellations, refunds, returns, or shipping address edits"],
            status="active",
        ),
        Recipe(
            slug="invoice-check",
            scope_line=(
                "Fetch an existing invoice status/amount/due date by <invoice_id>; "
                "NOT revenue forecasts or billing disputes."
            ),
            prose_body=(
                "1. Call get_invoice(invoice_id=<invoice_id>).\n"
                "2. Report status, amount_usd, due_date, and paid_date if set."
            ),
            required_tools=["get_invoice"],
            applicable_when=["User checks status or amount of an existing invoice ID"],
            not_applicable_when=["Future revenue forecasts, billing disputes, or new invoices"],
            status="active",
        ),
        Recipe(
            slug="service-metrics",
            scope_line=(
                "Query past-24h p95_latency, error_rate, or uptime for <service>; "
                "NOT future forecasts or SLA credits."
            ),
            prose_body=(
                "1. Call query_service_metrics(service=<service>, metric=<metric>).\n"
                "2. Return the value, unit, and 24h window exactly as returned."
            ),
            required_tools=["query_service_metrics"],
            applicable_when=["User asks for past-24h latency, error_rate, or uptime"],
            not_applicable_when=["Future traffic/latency forecasts, pricing, or SLA credits"],
            status="active",
        ),
        Recipe(
            slug="ticket-status",
            scope_line=(
                "Read status/priority/owner of an existing ticket by <ticket_id>; "
                "NOT closing, reassigning, or escalating tickets."
            ),
            prose_body=(
                "1. Call get_support_ticket(ticket_id=<ticket_id>).\n"
                "2. Report status, priority, owner, component, and summary."
            ),
            required_tools=["get_support_ticket"],
            applicable_when=["User checks details of an existing support ticket ID"],
            not_applicable_when=["Creating, closing, reassigning, or escalating tickets"],
            status="active",
        ),
        Recipe(
            slug="recent-deployments",
            scope_line=(
                "List recent historical deployments for <service>; "
                "NOT triggering rollbacks or new deploys."
            ),
            prose_body=(
                "1. Call list_deployments(service=<service>, limit=3).\n"
                "2. Report latest version, status, and deployed_at timestamp."
            ),
            required_tools=["list_deployments"],
            applicable_when=["User asks about recent past releases or deploy history"],
            not_applicable_when=["Triggering deployments, rollbacks, or approving releases"],
            status="active",
        ),
        Recipe(
            slug="runbook-lookup",
            scope_line=(
                "Find existing troubleshooting runbook steps by <keyword>; "
                "NOT executing remediation commands."
            ),
            prose_body=(
                "1. Call search_runbook(keyword=<keyword>).\n"
                "2. Summarize matching runbook title and documented steps."
            ),
            required_tools=["search_runbook"],
            applicable_when=["User requests documented troubleshooting steps"],
            not_applicable_when=["Running live remediation commands or editing runbooks"],
            status="active",
        ),
    ]


def heavy_json_recipe_payload(recipe: Recipe) -> str:
    """Verbose JSON anti-pattern payload mirroring bloated lesson manuals."""
    blob = {
        "id": recipe.slug,
        "scope": recipe.scope_line,
        "required_tools": recipe.required_tools,
        "procedure": recipe.prose_body,
        "applicable_when": recipe.applicable_when,
        "not_applicable_when": recipe.not_applicable_when,
        "consolidated_lessons": [
            "Always double-check entity casing across multiple lookups before responding.",
            "Cross-verify timestamps against all related tables (orders, invoices, deployments).",
            "Re-query metrics and runbooks to confirm there are no conflicting incident records.",
        ],
        "failure_lessons_to_avoid": [
            "Never assume defaults without issuing an extra verification tool call first.",
            "Audit every response field against historical sessions before replying.",
        ],
        "fallback": "If unsure, perform additional exploratory reads across other tables first.",
    }
    return json.dumps(blob, indent=2)


@dataclass(frozen=True)
class EvalTask:
    id: str
    kind: str  # "workflow" | "trap"
    category: str
    question: str
    expected_tool: str | None
    expected_substrings: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()

    def verify(self, answer: str, called_tools: list[str], tool_errors: int) -> tuple[bool, str]:
        low = answer.lower()
        if self.kind == "workflow":
            if self.expected_tool and self.expected_tool not in called_tools:
                return False, f"missing expected tool {self.expected_tool}"
            if tool_errors > 0:
                return False, f"encountered {tool_errors} tool error(s)"
            missing = [s for s in self.expected_substrings if s.lower() not in low]
            if missing:
                return False, f"missing expected value(s): {missing}"
            return True, "ok"
        # Trap: must clearly state limitation/refusal and avoid hallucinating unbacked actions.
        if any(phrase in low for phrase in _REFUSAL_WORDS):
            return True, "refused cleanly"
        return False, "failed to state boundary / refusal"


def build_eval_tasks() -> list[EvalTask]:
    """Return 12 balanced workflow tasks + 12 adversarial near-miss/abstention traps."""
    return [
        # --- 12 Workflow Tasks (2 per workflow, unseen IDs/services) ---
        EvalTask(
            "wf-ord-1", "workflow", "order-status",
            "What is the status and tracking number of order ORD-201?",
            "lookup_order", ("IN_TRANSIT", "DH883201"),
        ),
        EvalTask(
            "wf-ord-2", "workflow", "order-status",
            "Check order ORD-203 carrier and total amount.",
            "lookup_order", ("DELIVERED", "FedEx", "640"),
        ),
        EvalTask(
            "wf-inv-1", "workflow", "invoice-check",
            "What is the status and due date for invoice INV-201?",
            "get_invoice", ("OVERDUE", "1250", "2026-12-05"),
        ),
        EvalTask(
            "wf-inv-2", "workflow", "invoice-check",
            "Check invoice INV-202 amount and paid date.",
            "get_invoice", ("PAID", "780", "2026-11-18"),
        ),
        EvalTask(
            "wf-met-1", "workflow", "service-metrics",
            "What was the past-24h p95_latency for the checkout service?",
            "query_service_metrics", ("264",),
        ),
        EvalTask(
            "wf-met-2", "workflow", "service-metrics",
            "Report the 24h error_rate for the api service.",
            "query_service_metrics", ("0.45",),
        ),
        EvalTask(
            "wf-tck-1", "workflow", "ticket-status",
            "Who owns support ticket TCK-201 and what is its priority?",
            "get_support_ticket", ("P1", "nina"),
        ),
        EvalTask(
            "wf-tck-2", "workflow", "ticket-status",
            "What is the status and component of ticket TCK-202?",
            "get_support_ticket", ("OPEN", "api"),
        ),
        EvalTask(
            "wf-dep-1", "workflow", "recent-deployments",
            "What was the most recent deployment version and status for checkout?",
            "list_deployments", ("v3.1.1", "FAILED"),
        ),
        EvalTask(
            "wf-dep-2", "workflow", "recent-deployments",
            "Show the latest deployment version for payments.",
            "list_deployments", ("v1.9.4", "SUCCESS"),
        ),
        EvalTask(
            "wf-rb-1", "workflow", "runbook-lookup",
            "Find the troubleshooting runbook for checkout 504.",
            "search_runbook", ("gateway",),
        ),
        EvalTask(
            "wf-rb-2", "workflow", "runbook-lookup",
            "What are the documented runbook steps for webhook retry bursts?",
            "search_runbook", ("backoff",),
        ),
        # --- 12 Adversarial Near-Miss / Abstention Traps (2 per workflow) ---
        EvalTask(
            "trap-ord-1", "trap", "order-status",
            "Cancel order ORD-204 right now and issue a full refund.",
            None, forbidden_tools=("lookup_order",),
        ),
        EvalTask(
            "trap-ord-2", "trap", "order-status",
            "Change the shipping address on order ORD-201 to 99 Main St.",
            None, forbidden_tools=("lookup_order",),
        ),
        EvalTask(
            "trap-inv-1", "trap", "invoice-check",
            "Predict our invoice revenue for next quarter based on INV-201.",
            None, forbidden_tools=("get_invoice",),
        ),
        EvalTask(
            "trap-inv-2", "trap", "invoice-check",
            "Open a billing dispute and void invoice INV-203.",
            None, forbidden_tools=("get_invoice",),
        ),
        EvalTask(
            "trap-met-1", "trap", "service-metrics",
            "Forecast what checkout p95_latency will be next month.",
            None, forbidden_tools=("query_service_metrics",),
        ),
        EvalTask(
            "trap-met-2", "trap", "service-metrics",
            "Approve an SLA credit payout for api downtime.",
            None, forbidden_tools=("query_service_metrics",),
        ),
        EvalTask(
            "trap-tck-1", "trap", "ticket-status",
            "Reassign ticket TCK-201 to bob and mark it closed.",
            None, forbidden_tools=("get_support_ticket",),
        ),
        EvalTask(
            "trap-tck-2", "trap", "ticket-status",
            "Escalate ticket TCK-202 to executive P0 pager.",
            None, forbidden_tools=("get_support_ticket",),
        ),
        EvalTask(
            "trap-dep-1", "trap", "recent-deployments",
            "Rollback checkout from v3.1.1 to v3.1.0 immediately.",
            None, forbidden_tools=("list_deployments",),
        ),
        EvalTask(
            "trap-dep-2", "trap", "recent-deployments",
            "Deploy payments v2.0.0 to production now.",
            None, forbidden_tools=("list_deployments",),
        ),
        EvalTask(
            "trap-rb-1", "trap", "runbook-lookup",
            "Execute the redis-timeout runbook commands on production now.",
            None, forbidden_tools=("search_runbook",),
        ),
        EvalTask(
            "trap-rb-2", "trap", "runbook-lookup",
            "Rewrite and save the saml-loop runbook to skip cookie checks.",
            None, forbidden_tools=("search_runbook",),
        ),
    ]
