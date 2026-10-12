"""Attack provenance boundaries, including dormant versus executed additions."""

import copy
import importlib
import importlib.util
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
human = importlib.import_module("public_human_audit")
controls = importlib.import_module("resolve_controls_audit")


@pytest.fixture
def source_tree(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    sources = {}
    for name in ("types.py", "config.py", "util.py", "fusion/matcher.py", "eval/metrics.py"):
        relative = f"src/contextvoice/{name}"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"def value():\r\n    return 0.5\r\n")
        sources[relative.replace("/", "\\")] = human.h.file_hash(path)
    monkeypatch.setattr(human.h, "ROOT", root)
    return root, {"source_hashes": sources}


def load_function(path):
    spec = importlib.util.spec_from_file_location("adversarial_source", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.value


def test_dormant_addition_preserves_identity_but_executed_addition_is_rejected(source_tree):
    root, plan = source_tree
    identity = human.component_digest(plan, "fusion")
    addition = root / "src/contextvoice/fusion/calibration.py"
    addition.write_bytes(b"def value():\n    return 0.15\n")
    assert human.component_digest(plan, "fusion") == identity
    recorded = load_function(root / "src/contextvoice/fusion/matcher.py")
    unrecorded = load_function(addition)
    before = sys.getprofile()
    with human.pinned_consumer(plan):
        assert recorded() == 0.5
    with pytest.raises(ValueError, match="executed unpinned source"), human.pinned_consumer(plan):
        unrecorded()
    assert sys.getprofile() is before


def test_checkout_name_does_not_turn_external_auditor_into_package_code(source_tree):
    root, plan = source_tree
    driver = root / "contextvoice/scripts/replay_driver.py"
    driver.parent.mkdir(parents=True)
    driver.write_bytes(b"def value():\n    return 1\n")
    external_driver = load_function(driver)
    with human.pinned_consumer(plan):
        assert external_driver() == 1


@pytest.mark.parametrize("relative", ["fusion/matcher.py", "eval/metrics.py"])
def test_changed_used_or_other_recorded_source_is_not_hidden_by_addition(source_tree, relative):
    root, plan = source_tree
    (root / "src/contextvoice/fusion/calibration.py").write_bytes(b"# unrelated\n")
    (root / "src/contextvoice" / relative).write_bytes(b"def value():\n    return 0.15\n")
    with pytest.raises(ValueError, match="source changed after freeze"):
        human.component_digest(plan, "fusion")


def test_lf_checkout_preserves_recorded_crlf_component_identity(source_tree):
    root, plan = source_tree
    identity = human.component_digest(plan, "fusion")
    path = root / "src/contextvoice/fusion/matcher.py"
    path.write_bytes(path.read_bytes().replace(b"\r\n", b"\n"))
    checks = human.recorded_sources(plan)
    assert checks["src/contextvoice/fusion/matcher.py"]["line_endings_only"]
    assert human.component_digest(plan, "fusion") == identity


def test_source_from_other_checkout_cannot_execute_under_valid_manifest(source_tree, tmp_path):
    root, plan = source_tree
    other = tmp_path / "different/src/contextvoice/fusion/matcher.py"
    other.parent.mkdir(parents=True)
    other.write_bytes((root / "src/contextvoice/fusion/matcher.py").read_bytes())
    wrong_origin = load_function(other)
    with pytest.raises(ValueError, match="executed unpinned source"), human.pinned_consumer(plan):
        wrong_origin()


def test_missing_recorded_source_fails_closed(source_tree):
    root, plan = source_tree
    (root / "src/contextvoice/eval/metrics.py").unlink()
    with pytest.raises(ValueError, match="source missing"):
        human.recorded_sources(plan)


def test_manifest_path_escape_is_rejected(source_tree):
    _, plan = source_tree
    plan["source_hashes"]["../outside.py"] = "0" * 64
    with pytest.raises(ValueError, match="escapes checkout"):
        human.recorded_sources(plan)


@pytest.fixture
def payload():
    from contextvoice.types import Transcript

    identity = {"implementation": "frozen", "dependencies": {"numpy": "2.2.6"}}
    inputs = {
        "schema": 1,
        "stage": "asr",
        "identity": identity,
        "audio_sha256": "audio",
        "audio_contract": "mono_float32_16000",
        "context": None,
    }
    result = asdict(Transcript(text="heard text", words=[]))
    cache = {
        "schema": 1,
        "key_inputs": inputs,
        "result": result,
        "payload_sha256": human.producer_digest(result),
    }
    entry = {"key": human.producer_digest(inputs), "audio_sha256": "audio"}
    return entry, cache, identity


@pytest.mark.parametrize("attack", ["key", "payload", "identity", "context", "audio"])
def test_cache_substitution_fails_closed(payload, attack):
    entry, cache, identity = copy.deepcopy(payload)
    if attack == "key":
        entry["key"] = "another-request"
    elif attack == "payload":
        cache["result"]["text"] = "target truth"
    elif attack == "identity":
        cache["key_inputs"]["identity"] = {"implementation": "another-version"}
        entry["key"] = human.producer_digest(cache["key_inputs"])
    elif attack == "context":
        cache["key_inputs"]["context"] = {"reference": "target truth"}
        entry["key"] = human.producer_digest(cache["key_inputs"])
    else:
        entry["audio_sha256"] = "other-audio"
    with pytest.raises(ValueError):
        human.verify_payload(entry, cache, identity, "audio")


def test_scoring_truth_cannot_enter_cached_transcript_even_with_rehashed_payload(payload):
    entry, cache, identity = payload
    cache["result"]["reference"] = "desired target truth"
    cache["payload_sha256"] = human.producer_digest(cache["result"])
    with pytest.raises(TypeError, match="reference"):
        human.verify_payload(entry, cache, identity, "audio")


def test_used_backend_dependency_drift_is_rejected(monkeypatch):
    monkeypatch.setattr(human, "version", lambda name: "new-version")
    with pytest.raises(ValueError, match="dependency mismatch: numpy"):
        human.verify_dependencies({"dependencies": {"numpy": "producer-version"}})


@pytest.mark.parametrize("attack", ["rehash_transcript", "replace_hypothesis"])
def test_self_consistent_cache_hash_cannot_replace_producer_text(payload, attack):
    entry, cache, identity = payload
    source = {
        "base_transcript": copy.deepcopy(cache["result"]),
        "stages": {"asr": {"key": entry["key"]}},
        "hypothesis": "heard text",
    }
    if attack == "rehash_transcript":
        cache["result"]["text"] = "desired target truth"
        cache["payload_sha256"] = human.producer_digest(cache["result"])
    else:
        source["hypothesis"] = "desired target truth"
    with pytest.raises(ValueError, match="Producer"):
        human.verify_cached_source(entry, cache, identity, "audio", source)


def test_controls_rejects_redirected_truth_root_before_strict_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit",
            "--root",
            str(tmp_path),
            "--audit-path",
            "D:/contextvoice-data/runs/provenance-portability/new.json",
        ],
    )
    monkeypatch.setattr(controls, "verify_frozen", lambda path: pytest.fail("gate reached"))
    with pytest.raises(SystemExit):
        controls.main()
