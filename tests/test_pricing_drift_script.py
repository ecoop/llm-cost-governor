# Copyright (c) 2026 Eric Cooper. Licensed under MIT; see LICENSE.
"""Unit tests for scripts/check_pricing_drift.py.

The drift check is only useful if it fails loudly when a vendor page changes
shape. A parser that quietly matches nothing reports "no drift" for the entire
table — false reassurance, which is worse than no check. These tests run
against fixture Markdown; nothing here touches the network.
"""

import json
import re
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import check_pricing_drift
from check_pricing_drift import (
    ANTHROPIC_MD,
    ANTHROPIC_NAMES,
    BROKEN,
    DRIFT,
    OPENAI_MD,
    OPENAI_MODEL_MD,
    ExtractionFailed,
    anthropic_rates,
    find_table,
    money,
    openai_rates,
)

_ANTHROPIC_MD = """# Pricing

## Model pricing

| Model | Base input tokens | 5m cache writes | 1h cache writes | Cache hits and refreshes | Output tokens |
| :--- | :--- | :--- | :--- | :--- | :--- |
""" + "\n".join(
    f"| {name} | $5 / MTok | $6.25 / MTok | $10 / MTok | $0.50 / MTok | $25 / MTok |"
    for name in ANTHROPIC_NAMES
) + "\n"

# The layout OpenAI has used since October 2026: two standard tables, output
# before cached input, context notes in some names, and the same tables again
# under Batch at different prices.
_BANDED_HEADER = (
    "| Model | Short context input | Short context output | Short context cached input "
    "| Short context 30m write | Short context 12h write | Long context input "
    "| Long context output | Long context cached input | Long context 30m write "
    "| Long context 12h write |\n" + "| --- " * 11 + "|\n"
)
_FLAT_HEADER = "| Model | Input | Output | Cached input |\n| --- | --- | --- | --- |\n"
_BANDED_ROWS = "".join(
    f"| banded-{i} | $2.00 | $10.00 | $0.20 | $2.50 | $5.00 "
    f"| $4.00 | $15.00 | $0.40 | $5.00 | $10.00 |\n"
    for i in range(13)
) + (
    "| gpt-5.5 (<272K context length) | $5.00 | $30.00 | $0.50 | - | - "
    "| $10.00 | $45.00 | $1.00 | - | - |\n"
)
_FLAT_ROWS = "".join(f"| flat-{i} | $1.25 | $9.00 | $0.125 |\n" for i in range(15))

_OPENAI_MD = (
    "# Pricing\n\n### Standard pricing data\n\n"
    + _BANDED_HEADER + _BANDED_ROWS + "\n" + _FLAT_HEADER + _FLAT_ROWS
    + "\n### Batch pricing data\n\n"
    + _FLAT_HEADER + _FLAT_ROWS.replace("$1.25", "$0.625")
)


# ── cell parsing ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize(("cell", "want"), [
    ("$5 / MTok", 5.0), ("$0.125 / MTok", 0.125), ("$1,234 / MTok", 1234.0),
    ("  $10.00  ", 10.0), ("n/a", None), ("", None), ("Not listed", None),
])
def test_money_parses_price_cells(cell, want):
    assert money(cell) == want


# ── the loud-failure contract ──────────────────────────────────────────────────

def test_a_renamed_header_fails_rather_than_matching_nothing():
    with pytest.raises(ExtractionFailed, match="no table whose first header"):
        find_table("| Modell | Price |\n| --- | --- |\n| a | $1 |\n", "Model")


def test_partial_anthropic_coverage_is_an_extraction_failure():
    # The dangerous case: the page still parses, but most rows no longer match,
    # so every unmatched model is silently reported as "no drift".
    lines = _ANTHROPIC_MD.splitlines()
    trimmed = "\n".join(lines[:6] + lines[6:8]) + "\n"   # header, rule, 2 rows
    with pytest.raises(ExtractionFailed, match="matched only"):
        anthropic_rates(trimmed)


def test_too_few_openai_rows_is_an_extraction_failure():
    short = _OPENAI_MD.replace(_FLAT_ROWS, _FLAT_ROWS.splitlines(keepends=True)[0])
    with pytest.raises(ExtractionFailed, match="only 15 rows"):
        openai_rates(short)


@pytest.mark.parametrize(("parse", "md", "column"), [
    (openai_rates, _OPENAI_MD, "Short context cached input"),
    (openai_rates, _OPENAI_MD, "Long context output"),
    (openai_rates, _OPENAI_MD, "Cached input"),
    (anthropic_rates, _ANTHROPIC_MD, "5m cache writes"),
])
def test_a_missing_column_is_an_extraction_failure(parse, md, column):
    with pytest.raises(ExtractionFailed, match="missing column"):
        parse(md.replace(f"| {column} |", "| Something else |"))


def test_a_row_that_does_not_fit_its_header_is_an_extraction_failure():
    with pytest.raises(ExtractionFailed, match="3 cells under 4 headers"):
        openai_rates(_OPENAI_MD.replace("| flat-0 | $1.25 |", "| flat-0 |", 1))


@pytest.mark.parametrize(("table", "kind"), [
    (_BANDED_HEADER + _BANDED_ROWS, "banded"), (_FLAT_HEADER + _FLAT_ROWS, "flat"),
])
def test_losing_either_openai_table_is_an_extraction_failure(table, kind):
    with pytest.raises(ExtractionFailed, match=f"no {kind} table"):
        openai_rates(_OPENAI_MD.replace(table, ""))


def test_losing_the_openai_standard_heading_is_an_extraction_failure():
    # Falling back to the first table on the page could read Batch prices.
    with pytest.raises(ExtractionFailed, match="no section headed"):
        openai_rates(_OPENAI_MD.replace("### Standard pricing data", "### Prices"))


def test_two_openai_rows_for_one_model_is_an_extraction_failure():
    # Once the context notes are removed, one row would overwrite the other.
    md = _OPENAI_MD.replace("| banded-0 |", "| gpt-5.5 (>272K context length) |")
    with pytest.raises(ExtractionFailed, match="'gpt-5.5' more than once"):
        openai_rates(md)


# ── happy paths ────────────────────────────────────────────────────────────────

def test_anthropic_rows_map_display_names_to_model_ids():
    rates = anthropic_rates(_ANTHROPIC_MD)
    assert set(rates) == set(ANTHROPIC_NAMES.values())
    assert rates["claude-opus-5"] == {
        "input": 5.0, "cache_write": 6.25, "cache_read": 0.50, "output": 25.0,
    }


def test_anthropic_name_cell_tolerates_links_and_parentheticals():
    md = _ANTHROPIC_MD.replace(
        "| Claude Opus 5 |",
        "| Claude Opus 5 ([retired](https://example.com/x)) |",
    )
    assert "claude-opus-5" in anthropic_rates(md)


def test_openai_columns_are_matched_by_name():
    # Output now comes before cached input. Read by position, they would swap.
    assert openai_rates(_OPENAI_MD)["banded-0"] == {
        "input": 2.00, "output": 10.00, "cache_read": 0.20, "cache_write": 2.50,
        "long_input": 4.00, "long_output": 15.00, "long_cache_read": 0.40, "long_cache_write": 5.00,
    }


def test_anthropic_columns_are_matched_by_name():
    rows = [line.strip("|").split("|") for line in _ANTHROPIC_MD.splitlines()
            if line.startswith("|")]
    md = "\n".join("|" + "|".join([r[0], *reversed(r[1:])]) + "|" for r in rows)
    assert anthropic_rates(md) == anthropic_rates(_ANTHROPIC_MD)


def test_openai_reads_both_standard_tables_and_not_batch():
    rates = openai_rates(_OPENAI_MD)
    assert len(rates) == 29
    assert rates["flat-0"] == {"input": 1.25, "output": 9.00, "cache_read": 0.125}


def test_openai_context_note_is_removed_from_the_model_name():
    row = openai_rates(_OPENAI_MD)["gpt-5.5"]
    assert (row["input"], row["long_input"]) == (5.00, 10.00)
    assert row["cache_write"] is None


def test_every_mapped_anthropic_name_is_a_real_model_id():
    # A typo in the name map would silently exclude that model from the check.
    from llm_cost_governor.pricing import MODEL_PRICING

    unknown = [m for m in ANTHROPIC_NAMES.values() if m not in MODEL_PRICING]
    assert not unknown, f"drift check maps to ids absent from the table: {unknown}"


# ── main(): each vendor on its own, and the exit status ────────────────────────

_OPUS = {"capability": "chat", "provider": "anthropic",
         "input": 5.0, "output": 25.0, "cache_write": 6.25, "cache_read": 0.5}
_FLAT = {"capability": "chat", "provider": "openai",
         "input": 1.25, "output": 9.0, "cache_write": 0.0, "cache_read": 0.125}
_AGREES = {"claude-opus-5": _OPUS, "flat-0": _FLAT}


@pytest.fixture
def run_main(tmp_path, monkeypatch):
    """Run main() on a given table; a page that is an exception is raised."""
    def run(table, *, anthropic=_ANTHROPIC_MD, openai=_OPENAI_MD, model_pages=None):
        path = tmp_path / "pricing.json"
        path.write_text(json.dumps(table))
        pages = {ANTHROPIC_MD: anthropic, OPENAI_MD: openai}
        # The fixture's models are absent from these small tables. Give each a
        # status that excuses it, unless the test supplies its own page.
        excused = dict.fromkeys(openai_rates(_OPENAI_MD), "Status: Deprecated\n")
        for model, page in (excused | (model_pages or {})).items():
            pages[OPENAI_MODEL_MD.format(model)] = page

        def fetch(url):
            page = pages.get(url, _http_error(404))
            if isinstance(page, Exception):
                raise page
            return page

        monkeypatch.setattr(check_pricing_drift, "TABLE", path)
        monkeypatch.setattr(check_pricing_drift, "fetch", fetch)
        return check_pricing_drift.main()
    return run


def _http_error(code):
    return urllib.error.HTTPError("https://example.com", code, "error", None, None)


def test_agreement_exits_zero(run_main, capsys):
    assert run_main(_AGREES) == 0
    assert "compared: anthropic, openai" in capsys.readouterr().out


def test_one_broken_vendor_does_not_stop_the_other(run_main, capsys):
    drifted = {**_AGREES, "claude-opus-5": {**_OPUS, "input": 4.0}}
    assert run_main(drifted, openai="# Moved\n") == DRIFT | BROKEN
    captured = capsys.readouterr()
    assert "claude-opus-5" in captured.out
    assert "EXTRACTION FAILED (openai)" in captured.err

    drifted = {**_AGREES, "flat-0": {**_FLAT, "input": 1.0}}
    assert run_main(drifted, anthropic="# Moved\n") == DRIFT | BROKEN
    captured = capsys.readouterr()
    assert "flat-0" in captured.out
    assert "EXTRACTION FAILED (anthropic)" in captured.err


def test_a_broken_vendor_without_drift_is_only_broken(run_main, capsys):
    assert run_main(_AGREES, openai="# Moved\n") == BROKEN
    assert "(compared: anthropic)" in capsys.readouterr().out


@pytest.mark.parametrize(("error", "status"), [
    (_http_error(404), BROKEN), (_http_error(403), BROKEN),
    (_http_error(429), 0), (_http_error(503), 0),
    (urllib.error.URLError("no route"), 0), (TimeoutError(), 0),
])
def test_only_lasting_fetch_errors_count_as_broken(run_main, error, status):
    assert run_main(_AGREES, openai=error) == status


def test_nothing_compared_is_not_reported_as_agreement(run_main, capsys):
    assert run_main(_AGREES, anthropic=TimeoutError(), openai=TimeoutError()) == 0
    out = capsys.readouterr().out
    assert "Nothing compared" in out
    assert "No drift" not in out


def test_a_flat_row_for_a_banded_model_is_drift(run_main, capsys):
    row = {**_FLAT, "input": 5.0, "output": 30.0, "cache_read": 0.5}
    assert run_main({"gpt-5.5": row}) == DRIFT
    out = capsys.readouterr().out
    assert "in $5.0->10.0, out $30.0->45.0" in out


def test_a_chat_model_missing_from_its_vendor_page_is_drift(run_main, capsys):
    assert run_main({**_AGREES, "flat-99": _FLAT}) == DRIFT
    assert "flat-99" in capsys.readouterr().out
    embedding = {**_FLAT, "capability": "embedding"}
    assert run_main({**_AGREES, "flat-99": embedding}) == 0
    # A page we could not read says nothing about what it lists.
    assert run_main({**_AGREES, "flat-99": _FLAT}, openai=TimeoutError()) == 0


def _anthropic_row(name, price="$4 / MTok"):
    return f"| {name} " + f"| {price} " * 5 + "|\n"


@pytest.mark.parametrize("price", ["$4 / MTok", "Contact sales"])
def test_an_unknown_anthropic_model_is_drift(run_main, capsys, price):
    # Regression: Opus 5.6 was on the page, and the check skipped it silently.
    md = _ANTHROPIC_MD + _anthropic_row("Claude Opus 9 ([new](https://example.com))", price)
    assert run_main(_AGREES, anthropic=md) == DRIFT
    assert "Claude Opus 9 " in capsys.readouterr().out


@pytest.mark.parametrize("label", [
    "limited availability", "retired, except on Claude Models on Google Cloud (Google managed)",
])
def test_a_model_anthropic_labels_unavailable_is_skipped_visibly(run_main, capsys, label):
    md = _ANTHROPIC_MD + _anthropic_row(f"Claude Opus 9 ([{label}](https://example.com))")
    assert run_main(_AGREES, anthropic=md) == 0
    assert f'Skipped Claude Opus 9: Anthropic says "{label[:20]}' in capsys.readouterr().out


def test_a_label_does_not_stop_a_model_we_price_from_being_compared():
    md = _ANTHROPIC_MD.replace("| Claude Opus 5 |", "| Claude Opus 5 ([retired](https://x)) |")
    assert "claude-opus-5" in anthropic_rates(md)


def test_unknown_models_do_not_count_as_coverage():
    # Renaming every model must read as a broken check, not as many releases.
    with pytest.raises(ExtractionFailed, match="matched only 0"):
        anthropic_rates(_ANTHROPIC_MD.replace("| Claude ", "| Anthropic "))


@pytest.mark.parametrize(("page", "reason"), [
    ("# X\n\nStatus: Shut down\n", 'OpenAI says "Shut down"'),
    ("# X\n", "renamed or retired?"),
    (_http_error(404), "renamed or retired?"), (TimeoutError(), "renamed or retired?"),
])
def test_a_missing_openai_model_is_reported_with_openais_own_status(run_main, capsys, page, reason):
    assert run_main({**_AGREES, "flat-99": _FLAT}, model_pages={"flat-99": page}) == DRIFT
    assert f"not on the vendor page ({reason})" in capsys.readouterr().out


@pytest.mark.parametrize("page", ["# A current model\n", _http_error(404), TimeoutError()])
def test_a_new_openai_model_is_drift(run_main, capsys, page):
    assert run_main(_AGREES, model_pages={"banded-3": page}) == DRIFT
    out = capsys.readouterr().out
    assert "banded-3 " in out.split("PRICING DRIFT")[1]
    assert "banded-4 " not in out.split("PRICING DRIFT")[1]


@pytest.mark.parametrize("status", ["Deprecated", "Shut down"])
def test_a_model_openai_is_withdrawing_is_skipped_visibly(run_main, capsys, status):
    assert run_main(_AGREES, model_pages={"banded-3": f"Status: {status}\n"}) == 0
    assert f'Skipped banded-3: OpenAI says "{status}"' in capsys.readouterr().out


_BANDED = {"capability": "chat", "provider": "openai", "tiers": [
    {"max_input_tokens": 272000,
     "input": 2.0, "output": 10.0, "cache_write": 2.5, "cache_read": 0.2},
    {"input": 4.0, "output": 15.0, "cache_write": 5.0, "cache_read": 0.4},
]}


@pytest.mark.parametrize(("tier", "key", "label"), [
    (0, "output", "output"), (1, "input", "long_input"), (1, "cache_read", "long_cache_read"),
])
def test_drift_in_either_tier_of_a_tiered_row_is_reported(run_main, capsys, tier, key, label):
    # Regression: tiered rows were skipped, which hid a price rise on gpt-5.6-sol.
    assert run_main({**_AGREES, "banded-0": _BANDED}) == 0
    capsys.readouterr()
    tiers = [dict(t) for t in _BANDED["tiers"]]
    tiers[tier][key] = 99.0
    assert run_main({**_AGREES, "banded-0": {**_BANDED, "tiers": tiers}}) == DRIFT
    assert re.search(rf"banded-0 +{label} +ours \$99.0", capsys.readouterr().out)


def test_a_tiered_anthropic_model_keeps_both_lines():
    line = next(x for x in _ANTHROPIC_MD.splitlines() if x.startswith("| Claude Haiku 5.5 |"))
    md = _ANTHROPIC_MD + line.replace("$5 ", "$7 ").replace("5.5 |", "5.5 (for long prompts) |") + "\n"
    row = anthropic_rates(md)["claude-haiku-5-5"]
    assert (row["input"], row["long_input"]) == (5.0, 7.0)
