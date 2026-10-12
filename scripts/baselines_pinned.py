"""Run an explicitly frozen acoustic producer without changing the consumer checkout."""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

from baselines_harness import RealStages, digest, file_digest


class PinnedProducerStages(RealStages):
    """Old native source is isolated on D:; all identities are independently checked."""

    def __init__(self, config, archive: Path, protocol: Path, destination: Path):
        super().__init__(config)
        self.protocol = json.loads(protocol.read_text(encoding="utf-8"))
        self.archive_sha256 = file_digest(archive)
        if self.archive_sha256 != self.protocol["source_archive_sha256"]:
            raise ValueError("pinned producer source archive SHA256 mismatch")
        destination.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                target = (destination / member.filename).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError("unsafe pinned source archive member")
                if not member.is_dir() and member.filename.startswith("src/contextvoice/"):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(source.read(member))
        self.source_root = destination / "src/contextvoice"
        consumer = Path(__file__).resolve().parents[1] / "src/contextvoice"
        shared = ["types.py", "config.py", "util.py"]
        for name in shared:
            if file_digest(self.source_root / name) != file_digest(consumer / name):
                raise ValueError(f"shared contract changed since pinned producer: {name}")
        for stage, package in (("asr", "asr"), ("phones", "phonetics")):
            files = [self.source_root / name for name in shared]
            files.extend(sorted((self.source_root / package).rglob("*.py")))
            actual = digest([(str(p.relative_to(self.source_root)), file_digest(p)) for p in files])
            pinned = self.protocol["identities"][stage]
            if actual != pinned["implementation"]:
                raise ValueError(f"pinned source fingerprint mismatch: {stage}")
            requested = super().identity(stage)
            if {k: v for k, v in requested.items() if k != "implementation"} != {
                k: v for k, v in pinned.items() if k != "implementation"
            }:
                raise ValueError(f"pinned producer model/settings/dependencies differ: {stage}")

    def identity(self, stage):
        if stage not in {"asr", "phones"}:
            raise ValueError("pinned producer supports only native acoustic stages")
        return copy.deepcopy(self.protocol["identities"][stage])

    def _package(self, package):
        name = f"_baselines_pinned_{self.archive_sha256[:12]}_{package}"
        if name not in sys.modules:
            directory = self.source_root / package
            spec = importlib.util.spec_from_file_location(
                name, directory / "__init__.py", submodule_search_locations=[str(directory)]
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        return sys.modules[name]

    def _engine(self, key):
        if key not in self.engines:
            config = self.config
            if key == "asr":
                native = self._package("asr")
                engine_type = (
                    native.WhisperEngine if config.engine == "whisper" else native.ParakeetEngine
                )
                options = dict(config.asr_options)
                if config.engine == "whisper":
                    options.update(compute_type=config.compute_type, beam_size=config.beam_size)
                self.engines[key] = engine_type(model=config.model, device=config.device, **options)
            elif key == "phones":
                self.engines[key] = self._package("phonetics").PhonemeEngine(
                    model_id=config.phone_model, device=config.device, **config.phone_options
                )
            else:
                raise ValueError("pinned producer cannot run fusion or decoder")
        return self.engines[key]
