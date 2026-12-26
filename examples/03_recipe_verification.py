"""Custom RecipeVerifier gate enforcing domain rules before draft -> active promotion."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from dream_mem import (
    DreamMem,
    DreamMemConfig,
    Recipe,
    RecipeValidationError,
    Scope,
    StorageConfig,
)

# Example domain rule: any SQL-backed recipe must use SELECT only and include LIMIT.
_FORBIDDEN_SQL_RE = re.compile(r"\b(DROP|DELETE|UPDATE|INSERT|ALTER)\b", re.IGNORECASE)


def read_only_sql_verifier(recipe: Recipe) -> tuple[bool, str]:
    """Reject recipes mentioning mutating SQL or missing a LIMIT clause."""
    if _FORBIDDEN_SQL_RE.search(recipe.prose_body):
        return False, "Mutating SQL keywords are forbidden in global recipes"
    if "SELECT" in recipe.prose_body.upper() and "LIMIT" not in recipe.prose_body.upper():
        return False, "SQL recipes must include a LIMIT clause"
    return True, "read_only_sql=ok"


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        config = DreamMemConfig(storage=StorageConfig(db_path=Path(tmp) / "verify.db"))
        with DreamMem(config=config, verifiers=[read_only_sql_verifier]) as mem:
            # 1. Unsafe recipe fails custom verification and cannot be activated
            mem.propose_recipe(
                Recipe(
                    slug="bad-cleanup",
                    scope_line="Clean up old rows; NOT for active billing records.",
                    prose_body="1. Run DELETE FROM logs WHERE old = 1.",
                    not_applicable_when=["Active records"],
                )
            )
            ok, note, _ = mem.verify_recipe("bad-cleanup")
            print(f"bad-cleanup verified={ok}: {note}")
            try:
                mem.activate_recipe("bad-cleanup")
            except RecipeValidationError as exc:
                print(f"Blocked activation as expected: {exc}")

            # 2. Safe read-only recipe passes verification and activates cleanly
            mem.propose_recipe(
                Recipe(
                    slug="top-errors",
                    scope_line="List top recurring error codes in <window>; NOT live traces.",
                    prose_body=(
                        "1. Query SELECT code, COUNT(*) FROM errors WHERE ts >= <start> "
                        "GROUP BY code ORDER BY 2 DESC LIMIT 10.\n"
                        "2. Summarize counts and time window."
                    ),
                    required_tools=["execute_sql"],
                    not_applicable_when=["Live unaggregated stack traces"],
                )
            )
            ok, note, _ = mem.verify_recipe("top-errors")
            print(f"top-errors verified={ok}: {note}")
            mem.activate_recipe("top-errors")

            print("\nLoaded active recipe:")
            print(mem.load_recipe("top-errors", Scope(user_id="dev-1")))


if __name__ == "__main__":
    main()
