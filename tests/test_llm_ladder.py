import copy
import csv
import io
import json
import pathlib
import sys
import tempfile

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
        # Optional text fields render_html escapes / export copies: a
        # non-string used to pass validation, then crash with AttributeError
        lambda b: b.__setitem__("title", 123),
        lambda b: b["index"].__setitem__("notes", 123),
        lambda b: b["index"].__setitem__("source", ["not", "text"]),
        lambda b: b["models"][0].__setitem__("family", 123),
        # A 400-digit JSON integer overflowed math.isfinite() with a bare
        # OverflowError traceback instead of a clean refusal; same for a
        # huge scale bound or noise band.
        lambda b: b["models"][0]["scores"].__setitem__(
            "aa_intelligence", 10 ** 400),
        lambda b: b["metrics"]["aa_intelligence"].__setitem__(
            "scale", [0, 10 ** 400]),
        lambda b: b["index"].__setitem__("noise_band", 10 ** 400),
        # Falsy non-object scores used to be swallowed by `or {}`: the
        # model silently vanished from every metric, indistinguishable
        # from legitimately having no score. Only a missing key is that.
        lambda b: b["models"][0].__setitem__("scores", []),
        lambda b: b["models"][0].__setitem__("scores", 0),
        lambda b: b["models"][0].__setitem__("scores", False),
        lambda b: b["models"][0].__setitem__("scores", ""),
        lambda b: b["models"][0].__setitem__("scores", None),
        # A present-but-falsy index_version tag skipped the version-pin
        # check entirely (`if tag and ...`).
        lambda b: b["models"][0].__setitem__("index_version", 0),
        lambda b: b["models"][0].__setitem__("index_version", ""),
        lambda b: b["models"][0].__setitem__("index_version", None),
        lambda b: b["models"][0].__setitem__("index_version", False),
    ]
    for mutate in cases:
        _assert_refused(mutate)


def test_missing_scores_key_and_matching_tag_still_accepted():
    # The falsy-scores refusal must not overreach: no scores key at all
    # still means "no score" (excluded, not faked), and a tag that
    # matches the dataset pin is fine.
    data = copy.deepcopy(DATA)
    del data["models"][0]["scores"]
    data["models"][1]["index_version"] = "v5.1"
    L.validate(data)
    names = [r["name"] for r in L.rank_models(data, "aa_intelligence")]
    assert "Claude Opus 5.6" not in names


def test_metric_key_cannot_break_out_of_page():
    def rename(b):
        b["metrics"]["x');alert(1);//"] = b["metrics"].pop("aa_intelligence")
        for m in b["models"]:
            if "aa_intelligence" in (m.get("scores") or {}):
                m["scores"]["x');alert(1);//"] = m["scores"].pop(
                    "aa_intelligence")
    _assert_refused(rename)


def test_trailing_newline_does_not_sneak_past_anchored_patterns():
    # "$" in a Python regex also matches just before a trailing newline,
    # so ^...$ + match() accepted the metric key "aa_intelligence\n".
    # Rendered, that put a literal newline inside the onclick JS string
    # (show('aa_intelligence<LF>')), a syntax error that killed metric
    # switching for the whole page. fullmatch() closes the hole; the
    # snapshot-date pattern gets the same treatment so a newline-suffixed
    # date is refused as malformed, not misreported as a calendar error.
    def rename(b):
        b["metrics"]["aa_intelligence\n"] = b["metrics"].pop(
            "aa_intelligence")
        for m in b["models"]:
            if "aa_intelligence" in (m.get("scores") or {}):
                m["scores"]["aa_intelligence\n"] = m["scores"].pop(
                    "aa_intelligence")
    _assert_refused(rename)
    bad = copy.deepcopy(DATA)
    bad["index"]["snapshot_date"] = "2026-12-22\n"
    try:
        L.validate(bad)
    except L.LadderError as e:
        assert "must be an ISO date" in str(e)
    else:
        raise AssertionError("newline-suffixed snapshot_date must be refused")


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


def test_ties_break_by_name_not_dataset_order():
    shuffled = copy.deepcopy(DATA)
    shuffled["models"] = list(reversed(shuffled["models"]))
    for metric in DATA["metrics"]:
        assert ([r["name"] for r in L.rank_models(DATA, metric)]
                == [r["name"] for r in L.rank_models(shuffled, metric)])
    tied = [r["name"] for r in L.rank_models(DATA, "aa_intelligence")
            if r["score"] == 59]
    assert tied == sorted(tied, key=str.casefold)


def test_export_rows_carry_the_version_pin_on_every_row():
    rows = L.export_rows(DATA)
    assert rows
    for row in rows:
        assert row["index_version"] == "v5.1"
        assert row["snapshot_date"] == "2026-12-22"
        assert row["index_name"] == DATA["index"]["name"]
        assert row["metric_index_version"] == \
            DATA["metrics"][row["metric"]]["index_version"]
    # Export agrees with ranking, and a missing score stays missing:
    # Opus 5.6 has no coding score, so it gets no coding row.
    coding = [r for r in rows if r["metric"] == "aa_coding"]
    assert [r["name"] for r in coding] == \
        [r["name"] for r in L.rank_models(DATA, "aa_coding")]
    assert "Claude Opus 5.6" not in [r["name"] for r in coding]
    top = rows[0]
    assert (top["rank"], top["name"], top["score"]) == \
        (1, "Claude Opus 5.6", 65)
    assert top["gap_to_above"] is None


def test_csv_and_json_exports_round_trip():
    parsed = list(csv.DictReader(io.StringIO(L.render_csv(DATA))))
    assert len(parsed) == len(L.export_rows(DATA))
    assert parsed[0]["name"] == "Claude Opus 5.6"
    assert parsed[0]["score"] == "65" and parsed[0]["gap_to_above"] == ""
    assert parsed[1]["gap_to_above"] == "3"
    assert {r["same_tier_as_above"] for r in parsed} <= {"true", "false"}
    payload = json.loads(L.render_json(DATA))
    assert payload["index"] == {
        "name": DATA["index"]["name"], "version": "v5.1",
        "snapshot_date": "2026-12-22"}
    assert payload["rows"] == L.export_rows(DATA)


def test_csv_quotes_names_with_commas():
    data = copy.deepcopy(DATA)
    data["models"][0]["name"] = "Model, Mk. II"
    parsed = list(csv.DictReader(io.StringIO(L.render_csv(data))))
    assert parsed[0]["name"] == "Model, Mk. II"


def test_csv_neutralizes_spreadsheet_formulas():
    # Datasets get shared and the CSV gets opened in a spreadsheet: a
    # model named "=HYPERLINK(...)" must land as text, not a live formula.
    data = copy.deepcopy(DATA)
    data["models"][0]["name"] = '=HYPERLINK("https://evil.example","x")'
    data["models"][0]["family"] = "+2+2"
    data["metrics"]["aa_intelligence"]["label"] = "@SUM(A1:A9)"
    data["index"]["name"] = " -2+2"  # leading space does not defuse Excel
    parsed = list(csv.DictReader(io.StringIO(L.render_csv(data))))
    assert parsed[0]["name"].startswith("'=")
    assert parsed[0]["family"] == "'+2+2"
    assert parsed[0]["metric_label"] == "'@SUM(A1:A9)"
    assert parsed[0]["index_name"] == "' -2+2"
    # Other leading whitespace does not defuse it either.
    for prefix in ("\t", "\r", "\n", "\u00a0"):
        assert L._csv_safe(prefix + "=2+2") == "'" + prefix + "=2+2"
    assert L._csv_safe("plain text") == "plain text"
    # JSON is data, not a spreadsheet: values stay byte-for-byte raw.
    payload = json.loads(L.render_json(data))
    assert payload["rows"][0]["name"].startswith("=HYPERLINK")


def test_duplicate_json_keys_refused_not_last_wins():
    # json.load keeps the last duplicate silently: a file pinning both
    # v5.1 and v5.0.1 (or two scores for one metric) used to render
    # whichever came last, defeating the version pin.
    raw = json.dumps(DATA).replace(
        '"version": "v5.1"', '"version": "v5.1", "version": "v5.0.1"', 1)
    assert raw.count('"version"') > json.dumps(DATA).count('"version"')
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "dup.json"
        path.write_text(raw, "utf-8")
        try:
            L.load_dataset(str(path))
        except L.LadderError as e:
            assert "duplicate key" in str(e)
        else:
            raise AssertionError("duplicate keys must be refused")
        assert L.main([str(path), "-o", str(pathlib.Path(tmp) / "o.html")]) == 1


def test_invalid_utf8_dataset_refused_cleanly():
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "bad.json"
        path.write_bytes(b"\xff\xfe{}")
        try:
            L.load_dataset(str(path))
        except L.LadderError as e:
            assert "UTF-8" in str(e)
        else:
            raise AssertionError("invalid UTF-8 must raise LadderError")
        # CLI reports it as an error, not a traceback.
        assert L.main([str(path), "-o", str(pathlib.Path(tmp) / "o.html")]) == 1


def test_huge_integer_score_in_file_refused_cleanly():
    raw = json.dumps(DATA).replace(
        '"aa_intelligence": 65', '"aa_intelligence": 1' + "0" * 400, 1)
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "huge.json"
        path.write_text(raw, "utf-8")
        try:
            L.load_dataset(str(path))
        except L.LadderError:
            pass
        else:
            raise AssertionError("huge integer score must be refused")
        assert L.main([str(path), "-o", str(pathlib.Path(tmp) / "o.html")]) == 1


def test_cli_format_inference_and_explicit_format():
    dataset = str(pathlib.Path(__file__).resolve().parents[1]
                  / "data/ladder-2026-12-22.json")
    with tempfile.TemporaryDirectory() as tmp:
        csv_out = str(pathlib.Path(tmp) / "out.csv")
        assert L.main([dataset, "-o", csv_out]) == 0
        assert pathlib.Path(csv_out).read_text("utf-8").startswith(
            "index_name,index_version,snapshot_date,")
        json_out = str(pathlib.Path(tmp) / "out.txt")
        assert L.main([dataset, "-o", json_out, "--format", "json"]) == 0
        assert json.loads(pathlib.Path(json_out).read_text("utf-8"))["rows"]
        html_out = str(pathlib.Path(tmp) / "out.html")
        assert L.main([dataset, "-o", html_out]) == 0
        assert "版本口径警告" in pathlib.Path(html_out).read_text("utf-8")


def test_tier_uses_position_within_declared_scale():
    # Arena Elo scale is [1400, 1550]: tier must follow the bar-length
    # ratio (score - lo) / (hi - lo), not score / hi, which put every
    # Elo model in tier S regardless of its bar.
    assert L.tier(1526, 1550, 1400) == "A"   # 126/150 = 0.84
    assert L.tier(1472, 1550, 1400) == "C"   # 72/150 = 0.48
    elo = [r for r in L.export_rows(DATA) if r["metric"] == "arena_elo"]
    assert [r["tier"] for r in elo] == ["A", "A", "B", "C", "C"]
    # Zero-based scales are unchanged by the scale_min parameter.
    assert L.tier(65, 65) == "S" and L.tier(34, 65) == "C"


def test_metric_buttons_expose_pressed_state():
    page = L.render_html(DATA)
    assert page.count('aria-pressed="true"') == 1
    assert page.count('aria-pressed="false"') == len(DATA["metrics"]) - 1
    assert 'aria-hidden="true"' in page  # decorative bars


def test_output_must_not_overwrite_input_dataset():
    # The JSON export shares the dataset's .json extension, so
    # `-o <the dataset itself>` used to succeed (rc 0) and replace the
    # pinned source scores with the flattened export rows. Refuse,
    # including through a symlink or hard link to the same file, and
    # leave the dataset byte-for-byte intact.
    import os
    import shutil
    src = (pathlib.Path(__file__).resolve().parents[1]
           / "data/ladder-2026-12-22.json")
    with tempfile.TemporaryDirectory() as tmp:
        dataset = pathlib.Path(tmp) / "data.json"
        shutil.copy(src, dataset)
        before = dataset.read_bytes()
        assert L.main([str(dataset), "-o", str(dataset)]) == 1
        assert L.main([str(dataset), "-o",
                       str(pathlib.Path(tmp) / "." / "data.json")]) == 1
        link = pathlib.Path(tmp) / "link.json"
        os.symlink(dataset, link)
        assert L.main([str(dataset), "-o", str(link)]) == 1
        hard = pathlib.Path(tmp) / "hard.json"
        os.link(dataset, hard)
        assert L.main([str(dataset), "-o", str(hard)]) == 1
        assert dataset.read_bytes() == before
        # A distinct output path still works.
        out = pathlib.Path(tmp) / "out.json"
        assert L.main([str(dataset), "-o", str(out)]) == 0
        assert dataset.read_bytes() == before


def test_null_scale_means_default_scale_like_missing():
    # validate() treats an explicit null scale as "no scale declared"
    # (same as noise_band: null), but the renderers used
    # meta.get("scale", [0, 100]), which returns None for a present
    # null, so unpacking crashed every renderer with a bare TypeError
    # (and the CLI with a traceback) on a dataset validation accepted.
    # A generator emitting "scale": null for an unscaled metric must
    # render exactly like omitting the key.
    nulled = copy.deepcopy(DATA)
    nulled["metrics"]["aa_intelligence"]["scale"] = None
    missing = copy.deepcopy(DATA)
    del missing["metrics"]["aa_intelligence"]["scale"]
    L.validate(nulled)
    assert L.export_rows(nulled) == L.export_rows(missing)
    assert L.render_html(nulled) == L.render_html(missing)
    assert L.render_csv(nulled) == L.render_csv(missing)
    assert L.render_json(nulled) == L.render_json(missing)
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "null-scale.json"
        path.write_text(json.dumps(nulled), "utf-8")
        out = pathlib.Path(tmp) / "out.html"
        assert L.main([str(path), "-o", str(out)]) == 0
        assert "Claude Opus 5.6" in out.read_text("utf-8")


def test_unwritable_output_refused_cleanly():
    # A nonexistent output directory (or a directory as the output)
    # used to escape main() as a bare OSError traceback; the CLI should
    # report it and return 1 like every other refusal.
    dataset = str(pathlib.Path(__file__).resolve().parents[1]
                  / "data/ladder-2026-12-22.json")
    with tempfile.TemporaryDirectory() as tmp:
        missing_dir = str(pathlib.Path(tmp) / "nope" / "out.html")
        assert L.main([dataset, "-o", missing_dir]) == 1
        assert L.main([dataset, "-o", tmp]) == 1
