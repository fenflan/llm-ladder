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
    python3 llm_ladder.py data/ladder-2026-12-22.json -o ladder.csv
    python3 llm_ladder.py data/ladder-2026-12-22.json --format json
"""
import argparse
import csv
import datetime
import html
import io
import json
import math
import os
import re
import sys


class LadderError(ValueError):
    pass


def _no_duplicate_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            # json.load silently keeps the last duplicate, so a dataset
            # carrying both "version": "v5.1" and "version": "v5.0.1"
            # (or two scores for one metric) would render whichever came
            # last with no sign the file disagreed with itself.
            raise LadderError(
                f"duplicate key {key!r} in dataset JSON: refusing to "
                "guess which value was meant")
        obj[key] = value
    return obj


def load_dataset(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f, object_pairs_hook=_no_duplicate_keys)
    except UnicodeDecodeError as e:
        raise LadderError(f"dataset is not valid UTF-8: {e}") from None
    validate(data)
    return data


# Metric keys end up in HTML ids and an inline onclick handler, so keep
# them to a charset that needs no escaping in either place. These are
# matched with fullmatch(), not ^...$ + match(): in Python "$" also
# matches just before a trailing newline, so "aa_intelligence\n" passed
# the charset check and rendered onclick="show('aa_intelligence<LF>')" —
# a literal newline inside a JS string, which kills metric switching.
_METRIC_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_SNAPSHOT_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_GENERATIONS = ("new", "cur", "prev")


def _is_number(value):
    # bool is an int subclass (True would rank as score 1) and Python's
    # json accepts NaN/Infinity literals; neither is a real score.
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        # A JSON integer with hundreds of digits is a valid int but
        # math.isfinite() raises OverflowError converting it to float,
        # and the renderers' float arithmetic would too. No real score,
        # scale bound or noise band is anywhere near that range.
        return math.isfinite(value)
    except OverflowError:
        return False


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
    if not _SNAPSHOT_DATE.fullmatch(idx["snapshot_date"]):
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
    # Optional text fields are escaped/copied verbatim by the renderers;
    # a non-string here used to pass validation then crash render_html
    # with a bare AttributeError instead of a clean refusal.
    for field in ("title",):
        if field in data and not isinstance(data[field], str):
            raise LadderError(f"{field} must be a string")
    for field in ("notes", "source"):
        if field in idx and not isinstance(idx[field], str):
            raise LadderError(f"index.{field} must be a string")
    metrics = data.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        raise LadderError("metrics must define at least one metric")
    for key, m in metrics.items():
        if not _METRIC_KEY.fullmatch(key):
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
        if "family" in model and not isinstance(model["family"], str):
            raise LadderError(f"{name}.family must be a string")
        generation = model.get("generation", "cur")
        if generation not in _GENERATIONS:
            raise LadderError(
                f"{name} has unknown generation {generation!r} "
                f"(expected one of {', '.join(_GENERATIONS)})")
        # A model may carry its own index_version tag (e.g. copied from an
        # older table). If it disagrees with the dataset pin, refuse:
        # silently mixing versions is exactly the failure this tool exists
        # to prevent. A present-but-falsy tag (0, "", null) is malformed,
        # not "no tag": `if tag and ...` let it skip the check entirely.
        if "index_version" in model:
            tag = model["index_version"]
            if not _is_text(tag):
                raise LadderError(
                    f"{name}.index_version must be a non-empty string "
                    "when present")
            if tag != idx["version"]:
                raise LadderError(
                    f"{name} is tagged index {tag} but dataset pins "
                    f"{idx['version']}: scores across index versions are "
                    "not comparable, remove it or re-measure")
        # Likewise `model.get("scores") or {}` turned a malformed falsy
        # scores ([], 0, false, "", null — e.g. a generator emitting []
        # for "no scores") into an empty object, so the model silently
        # vanished from every metric, indistinguishable from a model
        # that legitimately has no score. Only a missing key means that.
        scores = model.get("scores", {})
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


def tier(score, scale_max, scale_min=0):
    # Position within the declared scale, the same ratio the bar length
    # uses. Dividing by scale_max alone put every Arena Elo model
    # (scale [1400, 1550]) in tier S however short its bar was.
    span = scale_max - scale_min
    r = (score - scale_min) / span if span else 0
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
    and same-tier flag when the gap is inside the noise band.

    Ties break by name, not by dataset order, so the same scores always
    render and export in the same order however the JSON was assembled —
    snapshot diffs then show score changes, not reshuffling."""
    noise = (data["index"].get("noise_band") or 0)
    rows = [m for m in data["models"]
            if metric in (m.get("scores") or {})]
    rows.sort(key=lambda m: (-m["scores"][metric],
                             m["name"].casefold(), m["name"]))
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


def _scale(meta):
    # validate() treats an explicit null scale as "no scale declared"
    # (likewise noise_band), but meta.get("scale", [0, 100]) returns
    # None for a present null, so unpacking it crashed every renderer
    # on a dataset validation had accepted. Null and missing must mean
    # the same default here.
    scale = meta.get("scale")
    return (0, 100) if scale is None else scale


EXPORT_FIELDS = (
    "index_name", "index_version", "snapshot_date",
    "metric", "metric_label", "metric_index_version",
    "rank", "name", "family", "generation", "score",
    "gap_to_above", "same_tier_as_above", "tier",
)


def export_rows(data):
    """One flat row per (metric, ranked model), for CSV/JSON export.

    Every row repeats the index name, version and snapshot date. A bare
    score column copied into a spreadsheet is exactly how cross-version
    comparisons happen, so the pin travels with each number, not just in
    a header someone can delete. Models without a score for a metric get
    no row for it — absence stays absence, never a filled-in old score."""
    idx = data["index"]
    rows = []
    for key, meta in data["metrics"].items():
        lo, hi = _scale(meta)
        for r in rank_models(data, key):
            rows.append({
                "index_name": idx["name"],
                "index_version": idx["version"],
                "snapshot_date": idx["snapshot_date"],
                "metric": key,
                "metric_label": meta["label"],
                "metric_index_version": meta["index_version"],
                "rank": r["rank"],
                "name": r["name"],
                "family": r["family"],
                "generation": r["generation"],
                "score": r["score"],
                "gap_to_above": r["gap_to_above"],
                "same_tier_as_above": r["same_tier_as_above"],
                "tier": tier(r["score"], hi, lo),
            })
    return rows


def _csv_safe(value):
    # Datasets get shared and the CSV gets opened in a spreadsheet, where
    # a cell starting with = + - @ (even after leading whitespace) is a live
    # formula, not text. Prefixing an apostrophe forces text in Excel /
    # Sheets / LibreOffice. JSON export stays raw: it is data, and its
    # consumers do not evaluate it.
    if isinstance(value, str) and value.lstrip(" \t\r\n\v\f\u00a0")[:1] in (
            "=", "+", "-", "@", "|", "%"):
        return "'" + value
    return value


def render_csv(data):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=EXPORT_FIELDS,
                            lineterminator="\n")
    writer.writeheader()
    for row in export_rows(data):
        writer.writerow({
            **{k: _csv_safe(v) for k, v in row.items()},
            "gap_to_above": ("" if row["gap_to_above"] is None
                             else row["gap_to_above"]),
            "same_tier_as_above": str(row["same_tier_as_above"]).lower(),
        })
    return buf.getvalue()


def render_json(data):
    idx = data["index"]
    return json.dumps({
        "title": data.get("title", "LLM Ladder"),
        "index": {k: idx[k] for k in
                  ("name", "version", "snapshot_date") if k in idx},
        "rows": export_rows(data),
    }, ensure_ascii=False, indent=2) + "\n"


BAND = {"S": "#b3392e", "A": "#d97a26", "B": "#1f8a70",
        "C": "#2f6fb3", "D": "#63738f"}


def render_html(data):
    idx = data["index"]
    metrics = data["metrics"]
    title = html.escape(data.get("title", "LLM Ladder"))
    sections = []
    buttons = []
    for n, (key, meta) in enumerate(metrics.items()):
        lo, hi = _scale(meta)
        rows = rank_models(data, key)
        bars = []
        for r in rows:
            pct = max(0.0, min(100.0, (r["score"] - lo) / (hi - lo) * 100))
            t = tier(r["score"], hi, lo)
            gap = "" if r["gap_to_above"] is None else (
                f'<span class="gap">−{r["gap_to_above"]:g}'
                f'{" ≈同档" if r["same_tier_as_above"] else ""}</span>')
            gen = {"new": "新入梯", "prev": "上一代"}.get(r["generation"], "")
            bars.append(
                f'<div class="row"><span class="rank">{r["rank"]}</span>'
                f'<span class="name">{html.escape(r["name"])}'
                f'{" <em>" + gen + "</em>" if gen else ""}</span>'
                # The bar repeats the score printed next to it; hide the
                # decoration from assistive tech instead of announcing it.
                f'<span class="bar" aria-hidden="true">'
                f'<i style="width:{pct:.1f}%;'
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
            f'<button type="button" data-metric="{key}" '
            f'aria-pressed="{"true" if n == 0 else "false"}" '
            f'onclick="show(\'{key}\')">'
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
<p role="group" aria-label="指标切换">{''.join(buttons)}</p>
{''.join(sections)}
<script>
function show(k){{document.querySelectorAll('section').forEach(s=>s.style.display='none');
document.getElementById('m-'+k).style.display='';
document.querySelectorAll('button[data-metric]').forEach(
b=>b.setAttribute('aria-pressed',b.dataset.metric===k?'true':'false'));}}
</script>
</body></html>
"""


_RENDERERS = {"html": render_html, "csv": render_csv, "json": render_json}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", help="ladder JSON dataset")
    ap.add_argument("-o", "--output",
                    help="output file (default ladder.<format>)")
    ap.add_argument("--format", choices=sorted(_RENDERERS),
                    help="output format; default: inferred from the "
                         "-o extension, else html")
    args = ap.parse_args(argv)
    fmt = args.format
    if fmt is None and args.output:
        ext = os.path.splitext(args.output)[1].lstrip(".").lower()
        fmt = ext if ext in _RENDERERS else "html"
    fmt = fmt or "html"
    output = args.output or f"ladder.{fmt}"
    # The dataset is the source of truth and the export is derived from
    # it, so writing over the input (easy to do by accident: the JSON
    # export shares the .json extension) would destroy the pinned
    # scores and leave only the flattened rows. Refuse, including via
    # a symlink or hard link to the same file.
    if (os.path.realpath(output) == os.path.realpath(args.dataset)
            or (os.path.exists(output) and os.path.exists(args.dataset)
                and os.path.samefile(output, args.dataset))):
        print(f"error: output {output!r} is the input dataset; "
              "refusing to overwrite it", file=sys.stderr)
        return 1
    try:
        data = load_dataset(args.dataset)
    except (LadderError, json.JSONDecodeError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    page = _RENDERERS[fmt](data)
    try:
        with open(output, "w", encoding="utf-8") as f:
            f.write(page)
    except OSError as e:
        print(f"error: cannot write {output!r}: {e}", file=sys.stderr)
        return 1
    idx = data["index"]
    print(f"{output}: {len(data['models'])} models, "
          f"{idx['name']} {idx['version']} @ {idx['snapshot_date']}, "
          f"{len(page.encode('utf-8'))} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
