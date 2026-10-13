import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "acoustic_verify_s2", Path(__file__).resolve().parents[2] / "scripts/acoustic_verify_s2.py"
)
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


def proposal(start, end, candidate, delta, *, selected=False):
    return {
        "start": start,
        "end": end,
        "candidate": candidate,
        "similarity": 0.8,
        "weight": 1,
        "phone_distance": 0.1,
        "generators": ["default"],
        "local_selected": selected,
        "evidence": [{"audio_local_delta": delta}],
    }


def policy(mode="rescue"):
    return {
        "mode": mode,
        "generator": "default",
        "field": "audio_local_delta",
        "forms": "written",
        "max_phone_distance": 0.42,
        "threshold": 0.5,
        "similarity_weight": 0,
        "context_weight": 0,
        "phone_weight": 0,
    }


def test_verifier_abstains_to_exact_heard_instead_of_unverified_local_edit():
    record = {
        "heard": "night controls",
        "local_text": "NITE controls",
        "proposals": [proposal(0, 5, "NITE", -1, selected=True)],
    }
    assert experiment.apply(record, policy("verify")) == "night controls"


def test_verifier_never_promotes_a_candidate_not_selected_by_local_resolver():
    record = {
        "heard": "night controls",
        "local_text": "night controls",
        "proposals": [proposal(0, 5, "NITE", 10)],
    }
    assert experiment.apply(record, policy("verify")) == "night controls"
    assert experiment.apply(record, policy()) == "NITE controls"


def test_conflicts_use_strongest_evidence_and_edits_use_original_offsets():
    record = {
        "heard": "speed recognition and night",
        "proposals": [
            proposal(0, 17, "speech recognition", 2),
            proposal(0, 5, "SPEED", 1),
            proposal(22, 27, "NITE", 3),
        ],
    }
    assert experiment.apply(record, policy()) == "speech recognition and NITE"


def test_zero_candidates_preserves_exact_heard():
    record = {"heard": "  do not change foo.ts!", "proposals": []}
    assert experiment.apply(record, policy()) == record["heard"]
