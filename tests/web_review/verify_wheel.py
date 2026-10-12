"""Validate an existing wheel without installing anything or importing checkout code."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path("D:/contextvoice-data/runs/review-web-console")

PROBE = r"""
import hashlib, io, json, sys, wave
from pathlib import Path
from fastapi.testclient import TestClient
from contextvoice.app import server
from contextvoice.app.pipeline import PipelineOptions, PipelineResult
from contextvoice.types import Candidate, ContextBundle, RichTranscript, Span

root = Path(sys.argv[1]).resolve()
assert Path(server.__file__).resolve().is_relative_to(root), server.__file__
assert server._console_directory() == root / 'contextvoice/web'
class Synthetic:
    options = PipelineOptions(asr='wheel review fixture', device='cpu', fusion='none')
    calls = 0
    def transcribe(self, audio, sample_rate, **kwargs):
        self.calls += 1
        assert sample_rate == 16000 and len(audio) == 1600
        return PipelineResult(RichTranscript([Span('wheel', 0, .1, [Candidate('wheel', 1)])]), ContextBundle())
    def prepare_context(self, **kwargs):
        return ContextBundle(), 'synthetic wheel'
fixture = Synthetic()
checks = []
with TestClient(server.create_app(fixture), base_url='http://127.0.0.1:8894') as client:
    for asset in ['', 'console.css', 'console.mjs', 'audio.mjs', 'protocol.mjs', 'recorder-worklet.js', 'mark.svg']:
        response = client.get('/console/' + asset)
        assert response.status_code == 200, (asset, response.status_code)
        assert "script-src 'self'" in response.headers['content-security-policy']
        assert response.headers['x-frame-options'] == 'DENY'
        assert response.headers['x-content-type-options'] == 'nosniff'
        checks.append('packaged asset+CSP: ' + (asset or 'index.html'))
    assert client.get('/console', follow_redirects=False).status_code == 307
    checks.append('canonical trailing slash')
    assert client.get('/docs').status_code == 404
    assert client.get('/redoc').status_code == 404
    assert client.get('/openapi.json').status_code == 200
    checks.append('third party docs disabled; schema available')
    health = client.get('/health').json()
    assert health['busy'] is False and health['asr_residency']['device'] is None
    assert fixture.calls == 0
    checks.append('health/residency perform no inference')
    output = io.BytesIO()
    with wave.open(output, 'wb') as audio:
        audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
        audio.writeframes(bytes(3200))
    response = client.post('/transcribe?output=json', content=output.getvalue(), headers={'Content-Type':'audio/wav','Origin':'http://127.0.0.1:8894'})
    assert response.status_code == 200 and response.json()['plain'] == 'wheel'
    checks.append('same-origin PCM reaches packaged synthetic pipeline')
with TestClient(server.create_app(Synthetic(), token='offline-wheel-token'), base_url='http://127.0.0.1:8894') as client:
    assert client.get('/console/').status_code == 401
    assert client.get('/console/', headers={'Authorization':'Bearer offline-wheel-token'}).status_code == 200
    checks.append('packaged console preserves token requirement')
print(json.dumps({'passed':len(checks),'checks':checks,'module':server.__file__,'console':str(server._console_directory())}))
"""


def verify(wheel: Path):
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    destination = EVIDENCE / f"wheel-unpacked-{digest[:12]}"
    destination.mkdir(exist_ok=True)
    assets = {}
    with zipfile.ZipFile(wheel) as archive:
        for member in archive.namelist():
            path = PurePosixPath(member)
            assert not path.is_absolute() and ".." not in path.parts and "\\" not in member
            assert (destination / member).resolve().is_relative_to(destination.resolve())
        for source in sorted((ROOT / "web").iterdir()):
            if not source.is_file():
                continue
            packaged = archive.read(f"contextvoice/web/{source.name}")
            assert packaged == source.read_bytes(), f"Wheel differs from checkout: {source.name}"
            assets[source.name] = hashlib.sha256(packaged).hexdigest()
        archive.extractall(destination)
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(destination)
    environment["PYTHONPYCACHEPREFIX"] = str(EVIDENCE / "pycache")
    environment["TEMP"] = environment["TMP"] = str(EVIDENCE)
    completed = subprocess.run(
        [sys.executable, "-c", PROBE, str(destination)],
        cwd=destination,
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    report = json.loads(completed.stdout)
    report.update(wheel=str(wheel), sha256=digest, asset_hashes=assets)
    (EVIDENCE / "wheel-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", required=True, type=Path)
    arguments = parser.parse_args()
    verify(arguments.wheel)
