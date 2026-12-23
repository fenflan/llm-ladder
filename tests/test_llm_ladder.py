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
