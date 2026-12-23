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
import html
import json
import sys


class LadderError(ValueError):
    pass


def load_dataset(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    validate(data)
    return data


def validate(data):
    idx = data.get("index") or {}
    for field in ("name", "version", "snapshot_date"):
        if not idx.get(field):
            raise LadderError(
                f"index.{field} is required: a score without its index "
                "version and snapshot date is not comparable to anything")
    metrics = data.get("metrics") or {}
    if not metrics:
        raise LadderError("metrics must define at least one metric")
    for key, m in metrics.items():
        if not m.get("index_version"):
            raise LadderError(f"metric {key!r} lacks index_version")
    models = data.get("models") or []
    if not models:
        raise LadderError("models must be a non-empty list")
    seen = set()
    for model in models:
        name = model.get("name")
        if not name:
            raise LadderError("every model needs a name")
        if name in seen:
            raise LadderError(f"duplicate model name: {name}")
        seen.add(name)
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
        for key, value in (model.get("scores") or {}).items():
            if key not in metrics:
                raise LadderError(f"{name} has unknown metric {key!r}")
            if not isinstance(value, (int, float)):
                raise LadderError(f"{name}.{key} must be a number")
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
