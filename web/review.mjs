/** Browser-only wording decisions. Candidate scores are evidence, not probabilities. */
export const KEEP_HEARD = -1;

export function reviewOptions(span) {
  const seen = new Set([span.heard]);
  return span.candidates.flatMap((candidate, index) => {
    if (seen.has(candidate.text)) return [];
    seen.add(candidate.text);
    return [{ ...candidate, index }];
  });
}

export function needsReview(span) {
  return reviewOptions(span).length > 0;
}

export function reviewProgress(result, selections) {
  const indices = result?.rich.spans.flatMap((span, index) => needsReview(span) ? [index] : []) ?? [];
  const pending = indices.filter(index => !selections.has(index));
  return { total: indices.length, pending, reviewed: indices.length - pending.length };
}

export function chooseWording(result, selections, index, choice) {
  const span = result?.rich.spans[index];
  if (!span || !needsReview(span)) return false;
  if (choice !== KEEP_HEARD && !reviewOptions(span).some(option => option.index === choice)) return false;
  selections.set(index, choice);
  return true;
}

export function reviewPlain(result, selections = new Map()) {
  if (!result.rich.spans.some(needsReview) && !selections.size) return result.plain;
  const wording = result.rich.spans.map((span, index) => {
    const choice = selections.get(index);
    if (choice === KEEP_HEARD || (choice === undefined && needsReview(span))) return span.heard;
    return span.candidates[choice ?? 0]?.text ?? span.heard;
  });
  // Native fusion partitions the original text, including separators. Other
  // adapters supply word spans. Align both to the ASR anchor instead of adding
  // spaces around punctuation or discarding the user's original whitespace.
  const original = result.rich.base?.text;
  if (typeof original === 'string') {
    let cursor = 0;
    let rendered = '';
    for (const [index, span] of result.rich.spans.entries()) {
      if (!span.heard) continue;
      const start = original.indexOf(span.heard, cursor);
      if (start < 0) return original;
      rendered += original.slice(cursor, start) + wording[index];
      cursor = start + span.heard.length;
    }
    return rendered + original.slice(cursor);
  }
  return wording.join(' ').trim();
}

/** Shortcuts are scoped to a focused review row, never to the whole document. */
export function reviewShortcut(event, span) {
  if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || event.repeat || event.isComposing) return null;
  if (event.target?.closest?.('input, textarea, select, [contenteditable]:not([contenteditable="false"])')) return null;
  const key = event.key.toLowerCase();
  if (key === 'k') return KEEP_HEARD;
  const options = reviewOptions(span);
  if (key === 'a') return options[0]?.index ?? null;
  if (/^[1-9]$/.test(key)) return options[Number(key) - 1]?.index ?? null;
  return null;
}

export function processingPolicy(health) {
  if (health?.local_only === true) return 'Local-only server policy';
  if (health?.local_only === false) return 'Cloud permitted · usage not reported';
  return 'Processing policy not reported';
}
