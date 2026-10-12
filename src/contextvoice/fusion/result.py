"""RichTranscript subtype with lossless, character-contiguous span rendering."""

from contextvoice.types import RichTranscript


class FusedTranscript(RichTranscript):
    """Spans partition the original text, including whitespace and punctuation.

    The shared type joins spans with spaces. Fusion instead concatenates its
    spans, so both untouched text and punctuation adjacent to replacements are
    preserved. It remains an isinstance(..., RichTranscript).
    """

    def plain(self) -> str:
        return "".join(span.best for span in self.spans)

    def annotated(self, min_alt_score: float = 0.15) -> str:
        out: list[str] = []
        for span in self.spans:
            alts = [candidate for candidate in span.candidates if candidate.score >= min_alt_score]
            if len(alts) <= 1:
                out.append(span.best)
            else:
                options = " | ".join(
                    f"{candidate.text} {candidate.score:.2f}" for candidate in alts
                )
                out.append(f'[[heard "{span.heard}" | {options}]]')
        return "".join(out)
