"""Keep offline GPU/spend locks real, but outside production namespaces."""

from __future__ import annotations

import os
import sys
import tempfile
from importlib.machinery import PathFinder
from pathlib import Path

import pytest
from filelock import FileLock

from contextvoice.config_paths import default_data_root

TEST_TEMP = default_data_root() / "runs/test-temp"


def pytest_configure(config):
    # Private-artifact guards only accept paths under the data root, so tmp_path
    # must live there too. pytest owns and prunes this dedicated directory.
    if config.option.basetemp is None:
        config.option.basetemp = str(default_data_root() / "runs" / "pytest-tmp")


class _IsolatedLockLoader:
    def __init__(self, loader, scope):
        self.loader = loader
        self.scope = scope

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        self.scope.patch(module)


class _OfflineLockScope:
    """Patch lock/storage objects on loaded or late-imported modules.

    The finder only participates in util/llm imports. It avoids eager application
    imports, and leaves tests' own gpu_lock/chat/spend monkeypatches intact.
    """

    def __init__(self, directory):
        self.directory = directory
        self.gpu_lock = FileLock(str(directory / "gpu.lock"))
        self.ledger_lock = FileLock(str(directory / "spend.lock"))
        self.originals = []

    def patch(self, module):
        if any(module is previous for previous, _ in self.originals):
            return
        replacements = (
            {"_GPU_LOCK": self.gpu_lock}
            if module.__name__ == "contextvoice.util"
            else {
                "_LEDGER_LOCK": self.ledger_lock,
                "LEDGER": self.directory / "spend.jsonl",
                "RUNS_DIR": self.directory,
            }
        )
        originals = {name: getattr(module, name) for name in replacements if hasattr(module, name)}
        self.originals.append((module, originals))
        for name in originals:
            setattr(module, name, replacements[name])

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in {"contextvoice.util", "contextvoice.llm"}:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = _IsolatedLockLoader(spec.loader, self)
        return spec

    def __enter__(self):
        for name in ("contextvoice.util", "contextvoice.llm"):
            module = sys.modules.get(name)
            if module is not None:
                self.patch(module)
        sys.meta_path.insert(0, self)
        return self

    def __exit__(self, *exc):
        sys.meta_path.remove(self)
        for module, originals in reversed(self.originals):
            for name, original in originals.items():
                setattr(module, name, original)
        # Do not force-release: ordinary contexts/destructors must release locks,
        # and worker threads must be joined by their owning fixtures.


@pytest.fixture(scope="session")
def _offline_lock_root():
    TEST_TEMP.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"pytest-locks-{os.getpid()}-", dir=TEST_TEMP) as root:
        yield Path(root)


@pytest.fixture(autouse=True)
def _isolate_offline_locks(request):
    if any(request.node.get_closest_marker(marker) for marker in ("gpu", "network")):
        yield
        return

    # Resolve the session root only for offline tests. No application imports in
    # fixture setup; doctor and reference-blind/lazy-import tests stay lazy.
    root = request.getfixturevalue("_offline_lock_root")
    with (
        tempfile.TemporaryDirectory(prefix="test-", dir=root) as directory,
        _OfflineLockScope(Path(directory)),
    ):
        # Autouse setup precedes local fixtures and teardown follows their
        # finalizers, including engine destruction and worker shutdown.
        yield
