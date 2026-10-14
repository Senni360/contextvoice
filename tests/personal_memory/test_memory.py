"""Synthetic review fixtures only: no app data, audio, cloud or GPU."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from contextvoice.context.personal_memory import PersonalMemory, ReviewAction
from contextvoice.data.correction_memory import correction_pairs, ingest_review_pack


EARLY = "2026-10-14T16:00:00Z"
LATE = "2026-10-14T17:00:00Z"


@pytest.fixture
def memory(tmp_path):
    return PersonalMemory(tmp_path / "memory.sqlite3")


def action(event_id="e1", **kwargs):
    return ReviewAction(**{
        "event_id": event_id, "source": "review_panel", "action": "accept",
        "heard": "you state", "intended": "useState", "reviewed_at": EARLY,
        **kwargs,
    })


def pack_state():
    pack = {"schema_version": 1, "pack_id": "synthetic", "created_at": EARLY, "clips": [{
        "id": "clip-1", "original_text": "rename you state now",
        "variants": [{"id": "v1", "text": "rename useState now"}],
        "metadata": {"memory_context": {"project": "demo"}},
    }]}
    reviews = {"schema_version": 1, "pack_id": "synthetic", "revision": 1,
               "updated_at": EARLY, "reviews": {"clip-1": {
                   "actual_said": "", "completed": False, "decisions": {"v1": "accept"},
               }}, "events": [{"event_id": "event-1", "clip_id": "clip-1", "action": "accept", "variant_id": "v1", "at": EARLY}]}
    return pack, reviews


def test_idempotent_persistent_scoped_counts(memory):
    a = action(context={"project": "demo"})
    assert memory.ingest([a]) == {"received": 1, "inserted": 1, "duplicates": 0}
    assert memory.ingest([a])["inserted"] == 0
    reopened = PersonalMemory(memory.path)
    assert reopened.lookup("you state") == []
    assert reopened.lookup("you state", context={"project": "other"}) == []
    matches = reopened.lookup("  YOU   state ", context={"project": "demo", "thread": "t"})
    assert [(m.intended, m.accepts) for m in matches] == [("useState", 1)]
    term, = reopened.terms(context={"project": "demo"})
    assert (term.text, term.spoken_forms, term.source) == ("useState", ["you state"], "personal_memory:explicit_review")
    assert reopened.stats() == {"events": 1, "review_packs": 0}


def test_reject_suppression_clear_and_reaccept(memory):
    memory.ingest([action(), action("e2"), action("reject", action="reject", review_id="r", reviewed_at=LATE)])
    assert memory.lookup("you state") == []  # a reject withholds even with two accepts
    match, = memory.lookup("you state", include_suppressed=True)
    assert (match.accepts, match.rejects, match.suppressed) == (2, 1, True)
    assert memory.terms() == []
    memory.ingest([action("clear", review_id="r", action="clear", reviewed_at="2026-10-14T18:00:00Z")])
    assert memory.lookup("you state")[0].accepts == 2
    memory.ingest([action("accept-r", review_id="r", reviewed_at="2026-10-14T19:00:00Z")])
    assert memory.lookup("you state")[0].accepts == 3


def test_strict_review_cutoff_and_scope_isolation(memory):
    memory.ingest([action(), action("reject", action="reject", reviewed_at=LATE, context={"project": "other"})])
    assert memory.lookup("you state", before=EARLY) == []
    assert memory.lookup("you state", before=LATE)[0].accepts == 1
    assert memory.lookup("you state", context={"project": "demo"})[0].rejects == 0
    assert memory.lookup("you state", context={"project": "other"}) == []


@pytest.mark.parametrize("source", ["t3", "t3_sent_diff", "silver", "asr", "implicit", "review_panel "])
def test_nonreview_provenance_rejected(memory, source):
    with pytest.raises(ValueError, match="only explicit"):
        memory.ingest([action(source=source)])
    assert memory.stats()["events"] == 0


def test_batch_atomicity_and_event_collision(memory):
    with pytest.raises(ValueError):
        memory.ingest([action(), action("invalid", reviewed_at="2026-10-14")])
    assert memory.stats()["events"] == 0
    memory.ingest([action()])
    with pytest.raises(ValueError, match="reused"):
        memory.ingest([action("other"), action(intended="anotherTerm")])
    assert memory.stats()["events"] == 1


def test_concurrent_replays_count_once(memory):
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: memory.ingest([action()]), range(8)))
    assert sum(r["inserted"] for r in results) == 1
    assert memory.lookup("you state")[0].accepts == 1


def test_pack_snapshot_replay_revocation_and_history(memory):
    pack, state = pack_state()
    assert ingest_review_pack(memory, pack, state)["inserted"] == 1
    assert ingest_review_pack(memory, pack, state)["inserted"] == 0
    assert memory.lookup("you state", context={"project": "demo"})[0].accepts == 1
    state["revision"] = 2
    state["updated_at"] = LATE
    state["reviews"]["clip-1"]["decisions"] = {}
    assert ingest_review_pack(memory, pack, state)["cleared"] == 1
    assert memory.lookup("you state", context={"project": "demo"}) == []
    assert memory.lookup("you state", context={"project": "demo"}, before=LATE)[0].accepts == 1
    state["revision"] = 3
    state["updated_at"] = "2026-10-14T18:00:00Z"
    state["reviews"]["clip-1"]["decisions"] = {"v1": "accept"}
    state["events"].append({"event_id": "event-2", "clip_id": "clip-1", "action": "accept", "variant_id": "v1", "at": state["updated_at"]})
    ingest_review_pack(memory, pack, state)
    assert memory.lookup("you state", context={"project": "demo"})[0].accepts == 1


def test_draft_not_gold_and_completed_answer_learns(memory):
    pack, state = pack_state()
    review = state["reviews"]["clip-1"]
    review["decisions"] = {}
    review["actual_said"] = "rename useState now"
    assert ingest_review_pack(memory, pack, state)["gold_clips"] == 0
    assert memory.terms(context={"project": "demo"}) == []
    state["revision"] = 2
    state["updated_at"] = LATE
    review["completed"] = True
    result = ingest_review_pack(memory, pack, state)
    assert result["gold_clips"] == 1
    assert memory.terms(context={"project": "demo"})[0].text == "useState"
    assert memory.lookup("you state", context={"project": "demo"}, before=LATE) == []
    # Uncompleting revokes the answer; merely saving a draft cannot train it.
    state["revision"] = 3
    state["updated_at"] = "2026-10-14T18:00:00Z"
    review["completed"] = False
    assert ingest_review_pack(memory, pack, state)["cleared"] == 1
    assert memory.terms(context={"project": "demo"}) == []


def test_gold_supersedes_incompatible_variant_accept(memory):
    pack, state = pack_state()
    state["reviews"]["clip-1"].update(completed=True, actual_said="rename you state now")
    assert ingest_review_pack(memory, pack, state)["inserted"] == 0
    assert memory.terms(context={"project": "demo"}) == []


def test_pack_deduplicates_variant_votes_and_preserves_rejection(memory):
    pack, state = pack_state()
    pack["clips"][0]["variants"].append({"id": "v2", "text": "rename useState now"})
    state["reviews"]["clip-1"]["decisions"]["v2"] = "accept"
    ingest_review_pack(memory, pack, state)
    assert memory.lookup("you state", context={"project": "demo"})[0].accepts == 1
    state["revision"] = 2
    state["updated_at"] = LATE
    state["reviews"]["clip-1"]["decisions"]["v2"] = "reject"
    ingest_review_pack(memory, pack, state)
    assert memory.lookup("you state", context={"project": "demo"}) == []
    assert memory.lookup("you state", context={"project": "demo"}, include_suppressed=True)[0].rejects == 1


def test_reject_only_does_not_create_term(memory):
    pack, state = pack_state()
    state["reviews"]["clip-1"]["decisions"]["v1"] = "reject"
    state["events"][0]["action"] = "reject"
    ingest_review_pack(memory, pack, state)
    assert memory.terms(context={"project": "demo"}) == []


@pytest.mark.parametrize("mutation", ["stale", "same_revision", "unknown_clip", "foreign_pack", "future_event"])
def test_invalid_snapshot_is_atomic(memory, mutation):
    pack, state = pack_state()
    ingest_review_pack(memory, pack, state)
    if mutation == "stale":
        state["revision"] = 0
    elif mutation == "same_revision":
        state["reviews"]["clip-1"]["decisions"] = {}
    elif mutation == "unknown_clip":
        state["reviews"]["unknown"] = {}
    elif mutation == "foreign_pack":
        state["pack_id"] = "other"
    else:
        state["events"][0]["at"] = LATE
    with pytest.raises(ValueError):
        ingest_review_pack(memory, pack, state)
    assert memory.stats() == {"events": 1, "review_packs": 1}


def test_replacements_are_bounded_and_insertions_not_learned():
    assert correction_pairs("rename you state.", "rename useState.") == [("you state", "useState")]
    assert correction_pairs("one", "one more") == []
    assert correction_pairs("one more", "one") == []
    assert correction_pairs("old " * 9, "new " * 9) == []


def test_dutch_mixed_review_is_preserved_without_translation(memory):
    pairs = correction_pairs("wijzig you state in het component", "wijzig useState in het component")
    assert pairs == [("you state", "useState")]
    memory.ingest([action(heard="coöperatie", intended="CoöperatieService")])
    match, = memory.lookup("COÖPERATIE")
    assert match.intended == "CoöperatieService"


def test_clear_requires_original_review_slot(memory):
    with pytest.raises(ValueError, match="original review id"):
        memory.ingest([action(action="clear")])
    assert memory.stats()["events"] == 0


def test_private_fields_not_in_repr_or_cli_errors(tmp_path):
    assert "you state" not in repr(action())
    reviews = tmp_path / "invalid.json"
    reviews.write_text('{"PRIVATE_SYNTHETIC_CANARY": broken}', encoding="utf-8")
    script = Path(__file__).resolve().parents[2] / "scripts" / "memory_ingest.py"
    env = dict(os.environ, PYTHONPATH=str(script.parent.parent / "src"))
    result = subprocess.run([sys.executable, str(script), "--pack", str(reviews), "--reviews", str(reviews)], capture_output=True, text=True, env=env)
    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "failed"
    assert "CANARY" not in result.stdout + result.stderr
    assert result.stderr == ""


@pytest.mark.skipif(os.name != "nt", reason="Windows D: contract")
def test_store_rejects_other_drives():
    with pytest.raises(ValueError, match="must stay"):
        PersonalMemory("C:/not-a-private-store/memory.sqlite3")
