import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
from noise_scan import dev_inputs


def test_test_removed_before_threshold_pipeline():
    manifest = {"dev": {"split": "dev"}, "test": {"split": "test"}}
    metadata = {"dev": {}, "test": {}}
    asr = {"dev": {"transcript": {}}, "test": {"transcript": {"text": "never pass this"}}}
    phones = {"dev": {}, "test": {"phones": "never pass this"}}
    assert all(set(mapping) == {"dev"} for mapping in dev_inputs(manifest, metadata, asr, phones))
