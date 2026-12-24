#!/usr/bin/env python3
"""llm-ladder: data-driven single-file LLM capability ladder generator.

One JSON dataset in, one self-contained HTML file out. Zero dependencies.

The point of this tool is version discipline. Composite indexes get
recalibrated between versions (AA v5.1 sits ~3 points below v5.0.1 for the
same models), so a score is meaningless without the index version that
produced it. Every dataset pins its index name + version + snapshot date,
the generator refuses to mix versions, and the rendered page carries the
"do not compare across versions" warning next to the numbers — not in a
footnote nobody reads.

Usage:
    python3 llm_ladder.py data/ladder-2026-12-22.json -o ladder.html
"""
import argparse
import datetime
import html
import json
import math
import re
import sys


class LadderError(ValueError):
    pass


def load_dataset(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    validate(data)
    return data


# Metric keys end up in HTML ids and an inline onclick handler, so keep
# them to a charset that needs no escaping in either place.
_METRIC_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_SNAPSHOT_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_GENERATIONS = ("new", "cur", "prev")


def _is_number(value):
    # bool is an int subclass (True would rank as score 1) and Python's
    # json accepts NaN/Infinity literals; neither is a real score.
    return (isinstance(value, (int, float))
            and not isinstance(value, bool) and math.isfinite(value))


def _is_text(value):
    return isinstance(value, str) and bool(value.strip())


def validate(data):
    if not isinstance(data, dict):
        raise LadderError("dataset must be a JSON object")
    idx = data.get("index")
    if not isinstance(idx, dict):
        raise LadderError("index must be an object pinning name, version "
                          "and snapshot_date")
    for field in ("name", "version", "snapshot_date"):
        if not _is_text(idx.get(field)):
            raise LadderError(
                f"index.{field} is required: a score without its index "
                "version and snapshot date is not comparable to anything")
    if not _SNAPSHOT_DATE.match(idx["snapshot_date"]):
        raise LadderError(
            f"index.snapshot_date {idx['snapshot_date']!r} must be an ISO "
            "date (YYYY-MM-DD): the pin is only useful if it is exact")
    try:
        datetime.date.fromisoformat(idx["snapshot_date"])
    except ValueError:
        raise LadderError(
            f"index.snapshot_date {idx['snapshot_date']!r} is not a real "
            "calendar date") from None
    noise = idx.get("noise_band")
    if noise is not None and not (_is_number(noise) and noise >= 0):
        raise LadderError("index.noise_band must be a non-negative number")
    metrics = data.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        raise LadderError("metrics must define at least one metric")
    for key, m in metrics.items():
        if not _METRIC_KEY.match(key):
            raise LadderError(
                f"metric key {key!r} must use letters, digits, '-' or '_' "
                "(it is embedded in the page's ids and click handlers)")
        if not isinstance(m, dict):
            raise LadderError(f"metric {key!r} must be an object")
        if not _is_text(m.get("label")):
            raise LadderError(f"metric {key!r} lacks a label")
        if not _is_text(m.get("index_version")):
            raise LadderError(f"metric {key!r} lacks index_version")
        scale = m.get("scale")
        if scale is not None:
            if (not isinstance(scale, (list, tuple)) or len(scale) != 2
                    or not all(_is_number(v) for v in scale)
                    or scale[0] >= scale[1]):
                raise LadderError(
                    f"metric {key!r} scale must be [low, high] numbers "
                    "with low < high")
    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise LadderError("models must be a non-empty list")
    seen = set()
    for model in models:
        if not isinstance(model, dict):
            raise LadderError("every model must be an object")
        name = model.get("name")
        if not _is_text(name):
            raise LadderError("every model needs a name")
        if name in seen:
            raise LadderError(f"duplicate model name: {name}")
        seen.add(name)
        generation = model.get("generation", "cur")
        if generation not in _GENERATIONS:
            raise LadderError(
                f"{name} has unknown generation {generation!r} "
                f"(expected one of {', '.join(_GENERATIONS)})")
        # A model may carry its own index_version tag (e.g. copied from an
        # older table). If it disagrees with the dataset pin, refuse:
        # silently mixing versions is exactly the failure this tool exists
        # to prevent.
        tag = model.get("index_version")
        if tag and tag != idx["version"]:
            raise LadderError(
                f"{name} is tagged index {tag} but dataset pins "
                f"{idx['version']}: scores across index versions are not "
                "comparable, remove it or re-measure")
        scores = model.get("scores") or {}
        if not isinstance(scores, dict):
            raise LadderError(f"{name}.scores must be an object")
        for key, value in scores.items():
            if key not in metrics:
                raise LadderError(f"{name} has unknown metric {key!r}")
            if not _is_number(value):
                raise LadderError(
                    f"{name}.{key} must be a finite number")
            scale = metrics[key].get("scale")
            if scale is not None and not scale[0] <= value <= scale[1]:
                # Rendering would silently clamp the bar to the scale end,
                # hiding what is almost certainly a typo or wrong scale.
                raise LadderError(
                    f"{name}.{key}={value:g} is outside the metric's "
                    f"declared scale [{scale[0]:g}, {scale[1]:g}]")
    return data


def tier(score, scale_max):
    r = score / scale_max if scale_max else 0
    if r >= 0.85:
        return "S"
    if r >= 0.70:
        return "A"
    if r >= 0.54:
        return "B"
    if r >= 0.43:
        return "C"
    return "D"


def rank_models(data, metric):
    """Models that have this metric, best first, with gap to the model above
    and same-tier flag when the gap is inside the noise band."""
    noise = (data["index"].get("noise_band") or 0)
    rows = [m for m in data["models"]
            if metric in (m.get("scores") or {})]
    rows.sort(key=lambda m: m["scores"][metric], reverse=True)
    out = []
    for i, m in enumerate(rows):
        score = m["scores"][metric]
        gap = None if i == 0 else round(rows[i - 1]["scores"][metric] - score, 2)
        out.append({
            "rank": i + 1,
            "name": m["name"],
            "family": m.get("family", ""),
            "generation": m.get("generation", "cur"),
            "score": score,
            "gap_to_above": gap,
            "same_tier_as_above": gap is not None and gap <= noise,
        })
    return out


BAND = {"S": "#b3392e", "A": "#d97a26", "B": "#1f8a70",
        "C": "#2f6fb3", "D": "#63738f"}


def render_html(data):
    idx = data["index"]
    metrics = data["metrics"]
    title = html.escape(data.get("title", "LLM Ladder"))
    sections = []
    buttons = []
    for n, (key, meta) in enumerate(metrics.items()):
        lo, hi = meta.get("scale", [0, 100])
        rows = rank_models(data, key)
        bars = []
        for r in rows:
            pct = max(0.0, min(100.0, (r["score"] - lo) / (hi - lo) * 100))
            t = tier(r["score"], hi)
            gap = "" if r["gap_to_above"] is None else (
                f'<span class="gap">−{r["gap_to_above"]:g}'
                f'{" ≈同档" if r["same_tier_as_above"] else ""}</span>')
            gen = {"new": "新入梯", "prev": "上一代"}.get(r["generation"], "")
            bars.append(
                f'<div class="row"><span class="rank">{r["rank"]}</span>'
                f'<span class="name">{html.escape(r["name"])}'
                f'{" <em>" + gen + "</em>" if gen else ""}</span>'
                f'<span class="bar"><i style="width:{pct:.1f}%;'
                f'background:{BAND[t]}"></i></span>'
                f'<span class="score">{r["score"]:g}</span>{gap}'
                f'<span class="tier">{t}</span></div>')
        display = "" if n == 0 else ' style="display:none"'
        sections.append(
            f'<section id="m-{key}"{display}>'
            f'<p class="meta">{html.escape(meta["label"])} · 口径 '
            f'{html.escape(str(meta["index_version"]))} · '
            f'{len(rows)} 个模型有此分（无分不显示，不拿旧版凑数）</p>'
            + "".join(bars) + "</section>")
        buttons.append(
            f'<button onclick="show(\'{key}\')">'
            f'{html.escape(meta["label"])}</button>')
    notes = html.escape(idx.get("notes", ""))
    source = html.escape(idx.get("source", ""))
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · {html.escape(str(idx['version']))} · {html.escape(str(idx['snapshot_date']))}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:880px;margin:2rem auto;padding:0 1rem;background:#10141c;color:#e8ecf3}}
.warn{{background:#3a2a12;border:1px solid #d97a26;border-radius:8px;padding:.8rem 1rem}}
.meta{{color:#9aa7bd}} button{{margin:.2rem;padding:.4rem .8rem;border-radius:6px;cursor:pointer}}
.row{{display:flex;align-items:center;gap:.6rem;margin:.35rem 0}}
.rank{{width:2rem;text-align:right;color:#9aa7bd}} .name{{width:15rem}}
.name em{{color:#f2c14e;font-style:normal;font-size:.8em}}
.bar{{flex:1;background:#232b3a;border-radius:4px;height:1.1rem}}
.bar i{{display:block;height:100%;border-radius:4px}}
.score{{width:3.5rem;font-weight:700}} .gap{{color:#9aa7bd;font-size:.85em;width:6rem}}
.tier{{width:1.2rem;color:#9aa7bd}}
</style></head><body>
<h1>{title}</h1>
<p class="meta">主尺：{html.escape(str(idx['name']))} <b>{html.escape(str(idx['version']))}</b>
· 快照 {html.escape(str(idx['snapshot_date']))} · {source}</p>
<div class="warn"><b>版本口径警告：</b>{notes}</div>
<p>{''.join(buttons)}</p>
{''.join(sections)}
<script>
function show(k){{document.querySelectorAll('section').forEach(s=>s.style.display='none');
document.getElementById('m-'+k).style.display='';}}
</script>
</body></html>
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", help="ladder JSON dataset")
    ap.add_argument("-o", "--output", default="ladder.html")
    args = ap.parse_args(argv)
    try:
        data = load_dataset(args.dataset)
    except (LadderError, json.JSONDecodeError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    page = render_html(data)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(page)
    idx = data["index"]
    print(f"{args.output}: {len(data['models'])} models, "
          f"{idx['name']} {idx['version']} @ {idx['snapshot_date']}, "
          f"{len(page)} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
