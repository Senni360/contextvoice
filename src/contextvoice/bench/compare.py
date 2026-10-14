"""Side-by-side comparison of two bench summaries."""


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _delta(a, b):
    if a is None or b is None:
        return None
    return b - a


def compare_summaries(left: dict, right: dict, *, left_label: str = "A", right_label: str = "B") -> dict:
    keys = (
        "term_acc",
        "wer_micro",
        "term_fa_total",
        "target_hits",
        "target_count",
        "successful",
        "failed",
    )
    metrics = {}
    for key in keys:
        lv, rv = left.get(key), right.get(key)
        metrics[key] = {left_label: lv, right_label: rv, "delta": _delta(lv, rv)}
    lat_left = left.get("latency_ms") or {}
    lat_right = right.get("latency_ms") or {}
    if not isinstance(lat_left, dict):
        lat_left = {}
    if not isinstance(lat_right, dict):
        lat_right = {}
    metrics["latency_p50_ms"] = {
        left_label: lat_left.get("p50_ms"),
        right_label: lat_right.get("p50_ms"),
        "delta": _delta(lat_left.get("p50_ms"), lat_right.get("p50_ms")),
    }
    metrics["latency_p95_ms"] = {
        left_label: lat_left.get("p95_ms"),
        right_label: lat_right.get("p95_ms"),
        "delta": _delta(lat_left.get("p95_ms"), lat_right.get("p95_ms")),
    }
    return {"metrics": metrics}


def format_compare_table(report: dict) -> str:
    left = report.get("left", "A")
    right = report.get("right", "B")
    lines = [f"metric                  {left[:14]:>14}  {right[:14]:>14}              Δ"]
    for name, values in report["metrics"].items():
        lines.append(
            f"{name:<24}{_fmt(values.get(left), 4):>14}  "
            f"{_fmt(values.get(right), 4):>14}  {_fmt(values.get('delta'), 4):>14}"
        )
    return "\n".join(lines)
