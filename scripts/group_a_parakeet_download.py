"""Download a pinned public NeMo checkpoint into this worker's private directory."""
from pathlib import Path
import json
import time
import urllib.request

ROOT = Path('D:/contextvoice-data/sprint3-groups/A/parakeet')
REVISION = '541d1f99c6b0c3cd0b11a95167540bb8edefd82b'
DEST = ROOT / 'models/tdt-v3/parakeet-tdt-0.6b-v3.nemo'


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print('checkpoint already exists', DEST.stat().st_size, flush=True)
        return
    url = f'https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/resolve/{REVISION}/parakeet-tdt-0.6b-v3.nemo?download=true'
    start = time.monotonic()
    try:
        with urllib.request.urlopen(url, timeout=45) as response, DEST.with_suffix('.partial').open('wb') as out:
            count = 0
            while chunk := response.read(4 * 1024 * 1024):
                out.write(chunk)
                count += len(chunk)
                (ROOT / 'download.json').write_text(json.dumps({'bytes': count, 'elapsed_s': time.monotonic() - start, 'revision': REVISION}))
        DEST.with_suffix('.partial').replace(DEST)
        print('checkpoint download complete', count, flush=True)
    except Exception as exc:
        (ROOT / 'download.json').write_text(json.dumps({'error_class': type(exc).__name__, 'message': 'redacted', 'elapsed_s': time.monotonic() - start}))
        print('checkpoint download failed', type(exc).__name__, flush=True)


if __name__ == '__main__':
    main()
