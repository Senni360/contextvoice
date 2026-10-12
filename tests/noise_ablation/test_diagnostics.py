import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
from noise_diagnostics import stream_disagreement


def test_diagnostic_compares_recognized_streams_without_reference():
    # Explicit synthetic unit fixture; never included in measurement artifacts.
    def stream(symbols):
        return {
            "phones": {
                "phones": [
                    {"symbol": s, "start": i, "end": i + 1, "prob": 0.9}
                    for i, s in enumerate(symbols)
                ]
            }
        }

    result = stream_disagreement(stream(["s", "t"]), stream(["s", "d"]))
    assert result["unit_edits"] == 1
    assert result["clean_units"] == 2
    assert 0 < result["normalized_weighted_distance"] < 1
