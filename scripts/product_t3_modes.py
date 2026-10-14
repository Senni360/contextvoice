"""Apply reproducible selectable output/gate modes ONLY to the isolated D: mic fork."""
from __future__ import annotations

import argparse
from pathlib import Path


def transform_mic(text):
    if 'data-contextvoice-output' in text:
        return text
    text = text.replace('const [seconds, setSeconds] = useState(0);',
                        'const [seconds, setSeconds] = useState(0);\n  const [outputMode, setOutputMode] = useState("plain");')
    text = text.replace('const result = contextVoiceResult(await response.json());', '''const payload: unknown = await response.json();
            if (!payload || typeof payload !== "object") throw new Error("Invalid dictation output.");
            const fields = payload as Record<string, unknown>;
            const selected = outputMode === "plain" ? fields.text : fields[outputMode];
            if (typeof selected !== "string") throw new Error("Update ContextVoice for this output mode.");
            const result = contextVoiceResult({ ...fields, text: selected });''')
    anchor = '<div className="flex shrink-0 items-center gap-1" data-contextvoice-phase={phase}>'
    text = text.replace(anchor, anchor + '''
      <select data-contextvoice-output aria-label="Dictation output mode" className="text-xs bg-transparent max-w-24"
        disabled={phase !== "idle" || disabled} value={outputMode} onChange={(event) => setOutputMode(event.target.value)}>
        <option value="plain">Default</option><option value="raw">Raw</option>
        <option value="corrected">Corrected</option><option value="agent">Agent</option>
      </select>''')
    if 'data-contextvoice-output' not in text or 'const selected = outputMode' not in text:
        raise ValueError("Mic source does not match the pinned fork")
    return text


def transform_bridge(text):
    if 'const proposalGate = process.env.CONTEXTVOICE_PROPOSAL_GATE' in text:
        return text
    anchor = 'const target = `http://127.0.0.1:${port}`;'
    text = text.replace(anchor, anchor + '''
  const proposalGate = process.env.CONTEXTVOICE_PROPOSAL_GATE ?? "none";
  const asr = process.env.CONTEXTVOICE_ASR ?? "whisper";
  const fusion = process.env.CONTEXTVOICE_PROJECT_LEXICON === "1" ? "lexicon" : "code-suggestions";
  const warm = asr === "whisper";
  const acoustic = warm && proposalGate === "none";''')
    text = text.replace('engines.asr !== "whisper"', 'engines.asr !== asr')
    text = text.replace('engines.fusion !== "code-suggestions"', 'engines.fusion !== fusion')
    text = text.replace('engines.acoustic_verify !== true', 'engines.acoustic_verify !== acoustic')
    text = text.replace('engines.keep_model_loaded !== true', 'engines.keep_model_loaded !== warm')
    text = text.replace('engines.decision !== "none" ||', 'engines.decision !== "none" ||\n        engines.proposal_gate !== proposalGate ||')
    if 'const proposalGate = process.env.CONTEXTVOICE_PROPOSAL_GATE' not in text:
        raise ValueError("Bridge source does not match the pinned fork")
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fork", default="D:/contextvoice-data/t3code-fork")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = Path(args.fork).resolve()
    allowed = Path("D:/contextvoice-data/t3code-fork").resolve()
    if root != allowed or not (root / ".git").exists():
        raise ValueError("Only the existing isolated D: fork may be modified")
    targets = {
        root / "apps/web/src/components/chat/ContextVoiceMic.tsx": transform_mic,
        root / "apps/web/vite/contextVoice.ts": transform_bridge,
    }
    changes = {path: transform(path.read_text(encoding="utf-8")) for path, transform in targets.items()}
    if not args.check:
        for path, text in changes.items():
            if text != path.read_text(encoding="utf-8"):
                path.write_text(text, encoding="utf-8")
    print("Isolated mic fork sprint modes checked" if args.check else "Isolated mic fork sprint modes applied")


if __name__ == "__main__":
    main()
