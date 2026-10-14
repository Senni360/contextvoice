"""Public catalogue feasibility only; never sends audio or reads private transcripts."""
from __future__ import annotations

import json
from pathlib import Path

from contextvoice import llm

MODELS = (
    "google/gemini-3.1-flash-lite", "google/gemini-3.8-flash",
    "google/gemini-3.5-flash", "google/gemini-3.1-pro-preview", "google/gemini-4-argon",
    "openai/gpt-audio-mini", "openai/gpt-audio",
    "mistralai/voxtral-small-24b-2507", "qwen/qwen3.8-omni-flash",
    "xiaomi/mimo-v2.6-flash", "thinkingmachines/inkling-small", "meta/muse-wonder",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free", "perceptron/perceptron-mk1.5",
)


def main():
    records = []
    for model in MODELS:
        row = {"model": model, "paid_probe_by_this_script": False}
        try:
            metadata = llm._model_metadata(model)
            row["audio_input"] = "audio" in metadata.get("architecture", {}).get("input_modalities", [])
            eligible = model.startswith("google/gemini-") or model in {"openai/gpt-audio", "openai/gpt-audio-mini"}
            row["guard_namespace_allowed"] = eligible
            if eligible and row["audio_input"]:
                prices, endpoints = llm._audio_endpoint_prices(model, False)
                row.update(verified_audio_endpoints=endpoints, worst_verified_prices=prices)
            else:
                row["excluded_reason"] = "existing_guard_audio_model_coverage"
        except (llm.BudgetExceeded, ValueError, KeyError, OSError) as error:
            row["metadata_status"] = type(error).__name__
        except Exception as error:  # noqa: BLE001 - public request failures categorized
            row["metadata_status"] = type(error).__name__
        records.append(row)
    path = Path("D:/contextvoice-data/sprint3-groups/C/catalog-feasibility.json")
    path.write_text(json.dumps({"scope": "Public model/endpoint metadata; no inference. Exclusion does not prove provider incapable.",
                               "records": records}, indent=2), encoding="utf8")
    print(json.dumps({"catalogue_candidates": len(records), "paid_calls": 0,
                      "verified_audio_routes": sum(bool(r.get("verified_audio_endpoints")) for r in records)}))


if __name__ == "__main__":
    main()
