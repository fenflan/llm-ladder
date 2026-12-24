import copy
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import llm_ladder as L  # noqa: E402

DATA = json.loads((pathlib.Path(__file__).resolve().parents[1]
                   / "data/ladder-2026-12-22.json").read_text("utf-8"))


def test_mixed_index_versions_refused():
    bad = copy.deepcopy(DATA)
    bad["models"][0]["index_version"] = "v5.0.1"  # dataset pins v5.1
    try:
        L.validate(bad)
    except L.LadderError as e:
        assert "not comparable" in str(e)
    else:
        raise AssertionError("mixed versions must be refused")


def test_missing_version_pin_refused():
    bad = copy.deepcopy(DATA)
    del bad["index"]["version"]
    try:
        L.validate(bad)
    except L.LadderError:
        pass
    else:
        raise AssertionError("unpinned dataset must be refused")


def _assert_refused(mutate):
    bad = copy.deepcopy(DATA)
    mutate(bad)
    try:
        L.validate(bad)
    except L.LadderError:
        return
    raise AssertionError("malformed dataset must be refused with LadderError")


def test_malformed_datasets_refused_cleanly():
    # Each of these used to be accepted (silently wrong output) or crash
    # render_html with a bare KeyError/TypeError instead of LadderError.
    cases = [
        lambda b: b["models"][0]["scores"].__setitem__("aa_intelligence", True),
        lambda b: b["models"][0]["scores"].__setitem__(
            "aa_intelligence", float("nan")),
        lambda b: b["models"][0]["scores"].__setitem__(
            "aa_intelligence", float("inf")),
        # 650 on a [0, 65] scale: a typo the bar clamp used to hide
        lambda b: b["models"][0]["scores"].__setitem__("aa_intelligence", 650),
        lambda b: b["index"].__setitem__("snapshot_date", "yesterday"),
        lambda b: b["index"].__setitem__("snapshot_date", "2026-02-30"),
        lambda b: b["index"].__setitem__("noise_band", -1),
        lambda b: b["metrics"]["aa_intelligence"].__setitem__("scale", [65, 0]),
        lambda b: b["metrics"]["aa_intelligence"].__setitem__("scale", [0]),
        lambda b: b["metrics"]["aa_intelligence"].pop("label"),
        lambda b: b["models"][0].__setitem__("generation", "new "),
        lambda b: b.__setitem__("models", {"name": "not a list"}),
    ]
    for mutate in cases:
        _assert_refused(mutate)


def test_metric_key_cannot_break_out_of_page():
    def rename(b):
        b["metrics"]["x');alert(1);//"] = b["metrics"].pop("aa_intelligence")
        for m in b["models"]:
            if "aa_intelligence" in (m.get("scores") or {}):
                m["scores"]["x');alert(1);//"] = m["scores"].pop(
                    "aa_intelligence")
    _assert_refused(rename)


def test_ranking_gap_and_noise_band():
    rows = L.rank_models(DATA, "aa_intelligence")
    assert rows[0]["name"] == "Claude Opus 5.6" and rows[0]["score"] == 65
    assert rows[1]["gap_to_above"] == 3 and not rows[1]["same_tier_as_above"]
    # Neon 59 vs Sonnet 5.6 59: gap 0, inside the 2-point noise band
    tied = [r for r in rows if r["score"] == 59]
    assert tied[1]["same_tier_as_above"]


def test_missing_score_excluded_not_faked():
    rows = L.rank_models(DATA, "aa_coding")
    names = [r["name"] for r in rows]
    assert "Claude Opus 5.6" not in names  # coding index unpublished
    assert rows[0]["name"] == "GPT-6.3 Astra" and rows[0]["score"] == 90.3


def test_html_carries_version_warning():
    page = L.render_html(DATA)
    assert "v5.1" in page and "版本口径警告" in page
    assert "Claude Opus 5.6" in page and "2026-12-22" in page
