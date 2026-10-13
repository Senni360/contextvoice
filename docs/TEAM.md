# Team rules (read fully before starting)

You are one of several GPT agents building ContextVoice in parallel. Read
`docs/ARCHITECTURE.md` first. These rules keep 10+ parallel agents from breaking each other.

## Workspace
- Main checkout: `C:\Users\senni\contextvoice` (branch `main`). **Only the lead edits or merges here.**
- Each worker gets its own git worktree, created by the lead before you start:
  `C:\Users\senni\contextvoice-wt\<name>` on branch `w/<name>`. Work and commit only there.
- Edit only the directories you own (see the table in ARCHITECTURE.md) plus `tests/<your-area>/`
  and `scripts/<your-area>_*.py`. Never edit `types.py`, `config.py`, `util.py`, `llm.py`,
  `pyproject.toml`. If you need a change there, put the request in your final summary.
- Commit early and often on your branch, with clear messages. Do not push `main`.

## Python
- Shared venv: `D:\contextvoice-data\venv\Scripts\python.exe` (Python 3.12, torch CUDA 12.8).
- Always run with `PYTHONPATH=<your worktree>\src` so your code (not main's) is imported.
- Missing package: `uv pip install --python D:\contextvoice-data\venv\Scripts\python.exe <pkg>`
  and list it under "new deps" in your summary. Do not run `uv sync`.
- Tests: `pytest tests/<area>` must pass without network and without GPU where possible
  (mark GPU/network tests with `@pytest.mark.gpu` / `@pytest.mark.network`).
- On Windows, put pytest temporary files on D: too: use
  `--basetemp D:\contextvoice-data\tmp\<your-name>-<run>` with a unique path per
  worker/run. Some storage-contract tests intentionally reject outputs on C:.
  Never share a basetemp directory across concurrent pytest processes.

## Storage, GPU, money
- Every model, dataset, cache or large output goes under `D:\contextvoice-data\` (models/, datasets/,
  runs/<your-name>/). Never put large files in the repo. `HF_HOME` is set by `contextvoice.config`.
- One RTX 3060 12 GB for everyone. Wrap any GPU job longer than ~2 min or above ~4 GB VRAM in
  `with contextvoice.util.gpu_lock():`. Free VRAM when done.
- LLM calls only through `contextvoice.llm.chat(..., tag="<your-name>")`. It enforces a shared
  OpenRouter budget (ledger at `D:\contextvoice-data\runs\spend.jsonl`). Prefer cheap fast models
  and the free local Ollama models (`ollama/qwen2.5:3b` is installed). Cap your own spend at the
  amount the lead gives you; check `contextvoice.llm.spent_usd()`.
- Secrets live only in `C:\Users\senni\contextvoice\.env`. Never print, log or commit them.

## Data
- Public datasets only, with a license that allows research use. Record name, URL, license and
  size in `docs/DATASETS.md` (data workers own that file).
- Prefer test/dev splits and subsets; total dataset footprint target < 40 GB.

## Finishing
Your final message is read by the lead, so make it a report:
1. What you built (files), how to run it.
2. Measured results with numbers (and how they were measured), or "not measured".
3. New deps, requests for shared-file changes.
4. Known issues and what you would do next.
Keep it under ~400 words. Make sure everything is committed on your branch.
