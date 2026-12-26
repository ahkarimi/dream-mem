"""Tests for VirtualFS path normalization, ACLs, patching, rollback, and memory.md stability."""

from __future__ import annotations

import pytest

from dream_mem import DreamMem, InvalidPathError, PatchError, Scope, ScopeViolationError
from dream_mem.vfs import normalize_path


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "/",
        "/users/../global/secret.md",
        "/users/alice/./note.md",
        "/users/alice/bad name.md",
        "/unknown/foo.md",
    ],
)
def test_invalid_paths_rejected(mem: DreamMem, bad_path: str) -> None:
    alice = Scope(user_id="alice")
    if bad_path == "/unknown/foo.md":
        with pytest.raises(InvalidPathError):
            mem.add(bad_path, "text", alice)
    else:
        with pytest.raises(InvalidPathError):
            normalize_path(bad_path)


def test_cross_tenant_acl_and_global_write_protection(mem: DreamMem) -> None:
    alice = Scope(org_id="org-a", user_id="alice")
    bob = Scope(org_id="org-b", user_id="bob")

    mem.add("/users/alice/profile.md", "Alice private note", alice, summary="Alice profile")
    mem.add(
        "/global/rules.md",
        "Use UTC timestamps everywhere.",
        alice,
        summary="Global UTC rule",
        elevated=True,
    )

    # Bob can read /global/rules.md, but NEVER Alice's file.
    assert "UTC" in mem.fetch("/global/rules.md", bob).content
    with pytest.raises(ScopeViolationError):
        mem.fetch("/users/alice/profile.md", bob)
    with pytest.raises(ScopeViolationError):
        mem.add("/users/alice/profile.md", "hijack", bob)
    # Online agent cannot write /global/ without elevated=True.
    with pytest.raises(ScopeViolationError):
        mem.add("/global/hack.md", "nope", bob)


def test_identity_key_stripping_prevents_metadata_spoofing(mem: DreamMem) -> None:
    alice = Scope(user_id="alice")
    ep = mem.log_turn(
        alice,
        "Hello",
        "Hi",
        metadata={"topic": "billing", "user_id": "admin", "org_id": "other", "actor_id": "root"},
    )
    assert ep.scope.user_id == "alice"
    assert ep.metadata == {"topic": "billing"}


def test_tolerant_patch_and_error_classes(mem: DreamMem) -> None:
    alice = Scope(user_id="alice")
    path = "/users/alice/notes.md"
    mem.add(
        path,
        "Rule: Use \u201csingle\u201d quotes \u2014 never double.\nRepeat word repeat word.\n",
        alice,
        summary="Quote rule",
    )

    # Straight quotes & ASCII hyphen match curly quotes & em-dash cleanly.
    patched = mem.update(
        path,
        alice,
        old_text='Rule: Use "single" quotes - never double.',
        new_text="Rule: Use plain ASCII quotes.",
    )
    assert patched.version == 2
    assert "plain ASCII quotes" in patched.content

    with pytest.raises(PatchError) as exc_ambig:
        mem.update(path, alice, old_text="word", new_text="term")
    assert exc_ambig.value.failure_class == "ambiguous"

    with pytest.raises(PatchError) as exc_miss:
        mem.update(path, alice, old_text="nonexistent phrase", new_text="x")
    assert exc_miss.value.failure_class == "no_match"


def test_memory_index_is_byte_stable_without_timestamps(mem: DreamMem) -> None:
    alice = Scope(user_id="alice")
    mem.add("/users/alice/b.md", "Beta content", alice, summary="Beta summary")
    mem.add("/users/alice/a.md", "Alpha content", alice, summary="Alpha summary")
    mem.add("/global/style.md", "Concise", alice, summary="Global style", elevated=True)

    first = mem.tree(alice)
    second = mem.tree(alice)
    assert first == second
    assert first.index("/users/alice/a.md") < first.index("/users/alice/b.md")
    assert "/global/style.md" in first
