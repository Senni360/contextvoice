# Independent web security review

## Lead closure integration — 2026-10-12 20:19 CEST (18:19 UTC)

**R1 is closed for both documented reproductions.** `w/review-closure` merges
preserved review tip `a356673` with all three independent review commits as
ancestors. Main fix `54ac0c4`, inherited through `80c2d6e`, disables the external
interactive documentation. The unchanged parametrized `/docs` and `/redoc`
assertions passed with `--runxfail` before their strict xfail decorator was
removed. A separate model-free ASGI probe confirmed **`/docs` 404, `/redoc` 404,
`/openapi.json` 200**, with zero synthetic transcription requests.

Scoped independent pytest across decoder/security/console: **114 passed,
2 skipped in 4.41 s**, after adopting tested web fix `36a868b`. The skips are
Windows true-symlink privilege error 1314;
the junction traversal test passed. Scoped Ruff lint/format passed. Logs:
`D:/contextvoice-data/runs/review-closure/pytest-webfix-final.txt`. Main `e417f16`
is inherited; web assets exactly match owner fix `36a868b`. No browser rerun or
new wheel claim, direct production edit, dependency, cloud/model/GPU call, real mic or OS
clipboard use; spend **$0**. Historical proof and limitations remain below.

## Historical independent review (preserved)

2026-10-12; `w/review-web-security`. Read TEAM/ARCHITECTURE/WEB_BRIDGE,
bridge source/tests fully. Initial base `1da0567`; validated integrated bridge
`239bae4`; final rebase `be60d7f` changes no reviewed source/tests. Only this report
and `tests/web_security_review/` changed. Production/shared/UI files remained read-only.

## Ranked finding / owner request

**R1 — P2, open: API docs import third-party privileged browser code.**
`app/server.py:create_app` uses FastAPI's default `/docs` and `/redoc`.
Unauthenticated navigation on the default tokenless server returns HTML importing
jsDelivr Swagger UI/ReDoc scripts, external styles/fonts/favicon, without CSP.
These scripts execute as the local API origin; Origin rejection cannot isolate
them from same-origin API calls. This is inherited API behavior, not introduced
by the console bridge. No compromised CDN or exfiltration was simulated.

Proof: `test_docs_resources.py`, two strict xfails; `--runxfail` reproduces
**two assertion failures** listing external URLs. Server/lead request: disable
interactive docs or self-host resources with suitable CSP. No production edits
made. Known wheel asset inclusion remains a lead-owned packaging dependency.

## Measured checks

- Owned + bridge + server/CLI + safety: **188 passed, 2 skipped, 2 strict xfailed
  in 3.84 s**. Prior application review: **57 passed in 6.68 s**; R1-R4 remain closed.
- Ruff check/format and `git diff --check` pass. Windows junction traversal is
  blocked; two true-symlink cases skip with Windows privilege error 1314.
- T3 private preview, real ASGI bridge, fake pipeline, read-only UI candidate:
  same-origin WAV transcription/context refresh succeed. Two foreign simple
  POSTs, four JSON/audio preflights and one sandbox-null POST return 403;
  pipeline counters do not increase. Token navigation returns 401.
- Malicious transcript/formats/alternatives/warnings/options/context/error text
  creates no injected elements or handlers. CSP blocks inline script, base
  changes, cross-origin connection and framing. Normal UI console has no errors;
  deliberate denial probes produce expected CSP/CORS errors. Own tab/server closed.

## Reproduction / limits

Use shared Python, `PYTHONPATH=$PWD/src`, missing `CONTEXTVOICE_ENV`, budget zero,
offline model flags, empty CUDA visibility and TEMP/TMP/basetemp under
`D:/contextvoice-data/runs/review-web-security`. Run:

```text
python -B -m pytest tests/web_security_review tests/web_bridge tests/app/test_server_cli.py tests/app/test_safety.py -q -ra -p no:cacheprovider
python -B -m pytest tests/web_security_review/test_docs_resources.py --runxfail
python -B -m pytest tests/app_review -q
python -B -m ruff check --no-cache tests/web_security_review
python -B -m ruff format --check --no-cache tests/web_security_review
```

Browser fixture: `browser_fixture.py --ui-root <owner>/web --evidence <D:>/browser-evidence.json`.
Logs and `browser-results.json` are on D:. UI remains an unmerged candidate.
Uvicorn trusts loopback forwarded scheme; no browser bypass reproduced.
True symlinks, wheel artifact, real mic/models/GPU/clipboard remain unverified.
No external network, secrets, installs, subagents, main writes or pushes.
New dependencies/shared changes none; spend **$0**.
