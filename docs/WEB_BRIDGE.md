# Local browser API bridge

Start the existing `contextvoice serve` command and open
`http://127.0.0.1:8765/console/` on that same server. The server mounts `/console`
with `StaticFiles(html=True)` when `web/index.html` exists at the source root;
installed packages fall back to `contextvoice/web/index.html`. Source assets win
when both locations exist. `/console` redirects to `/console/`. An installation
without assets keeps the API available and returns 404 for the console.

The existing `/health`, `/transcribe`, and `/context/refresh` contracts are
unchanged, including `/health`'s server-owned `engines.keep_model_loaded` and
`asr_residency` fields. The default upload limit remains 32 MiB and the default
recording duration limit remains **60 seconds**. Frontend recording controls must use that
limit. Engine selection and cloud permission remain server-owned.

## Browser boundary

An Origin-bearing request is accepted only if its HTTP(S) scheme, hostname, and
effective port match `request.url`, and both authorities use exactly `localhost`,
`127.0.0.1`, or `[::1]` (hostname comparison ignores case). Omitted HTTP port 80
and HTTPS port 443 compare equal to those explicit ports. Different loopback
names are different origins; changing from localhost to 127.0.0.1 is rejected.

Foreign, null, empty, opaque, duplicate, or malformed Origins are rejected before
body processing or ASR loading. Userinfo, paths (including `/`), query/fragment
delimiters, whitespace/control characters, and other hostnames or IP spellings
are rejected. A matching DNS-rebinding hostname never becomes an allowed browser
authority. Raw Host headers are validated as well, so malformed Host suffixes
cannot be reinterpreted as request paths. There are no CORS grants or wildcard
headers. Native requests without Origin retain their existing behavior,
including bearer authentication.

Origin and Referer are **not authorization tokens**. A configured bearer token
is still required on every route, including console HTML and assets. An ordinary
browser navigation cannot attach that bearer header, so the console is not
directly usable on a token-enabled server without a separately supplied
authenticated browser integration. Tokens are never inferred from Origin,
Referer, cookies, or URL parameters. The bridge provides no token bypass.

Console responses (including redirects and rejection/error responses) carry
`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, and a Content Security
Policy that allows assets and connections only from the same origin, disallows
inline scripts/styles, and forbids embedding, plugins, and base URL changes.
Frontend assets must use local JS/CSS, fonts, and images; no CDNs or external
requests. Microphone permission and recording behavior belong to the frontend.

## Packaging and offline verification

The lead owns `pyproject.toml`. Include checkout assets in wheels with:

```toml
[tool.hatch.build.targets.wheel.force-include]
"web" = "contextvoice/web"
```

The fallback is implemented; wheel inclusion requires that shared-file change.

From the worker checkout in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD/src"
$env:TEMP = 'D:/contextvoice-data/runs/web-bridge/tmp'
$env:TMP = $env:TEMP
D:/contextvoice-data/venv/Scripts/python.exe -m pytest tests/web_bridge tests/app/test_server_cli.py -q
D:/contextvoice-data/venv/Scripts/python.exe -m ruff check src/contextvoice/app/server.py tests/web_bridge
```

Create the temp directory first. Tests use in-process API clients and mocked lazy
ASR, and check origins, bearer policy, invalid audio, the duration default,
checkout/packaged asset routing, and console headers. Actual browser, microphone,
GPU, and UI tests are owned elsewhere.
