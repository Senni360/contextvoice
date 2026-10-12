import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location('noise_protocol', Path(__file__).parents[2] / 'scripts/noise_protocol.py')
protocol = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(protocol)


def test_duplicate_cache_ids_rejected():
    with pytest.raises(ValueError, match='duplicate'):
        protocol.unique([{'id': 'same'}, {'id': 'same'}])


def test_retry_truth_discarded(tmp_path):
    path = tmp_path / 'retry.json'
    path.write_text(json.dumps({'records': [{'id': 'x', 'reference': 'SECRET', 'target_terms': ['SECRET'], 'no_context': {'transcript': {'text': 'heard', 'words': []}, 'metrics': {'truth': 'SECRET'}}}]}))
    records, provenance = protocol.load_asr(path)
    assert 'SECRET' not in json.dumps(records)
    assert records['x']['audio_sha256'] is None
    assert provenance['sha256'] == protocol.sha256(path)


def test_phone_hash_mismatch_rejected(tmp_path):
    path = tmp_path / 'phones.jsonl'
    path.write_text(json.dumps({'id': 'x', 'audio_sha256': 'wrong'}) + '\n')
    with pytest.raises(ValueError, match='hash mismatch'):
        protocol.load_phones(path, {'x': {'audio_sha256': 'correct'}})
