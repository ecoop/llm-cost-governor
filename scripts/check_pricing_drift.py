#!/usr/bin/env python3
# Copyright (c) 2026 Eric Cooper. Licensed under MIT; see LICENSE.
"""Compare the shipped pricing table against the vendors' published rates.

Run daily in CI. Reports disagreements; **never edits the table**. A parser
bug that silently "corrects" a rate would be worse than the stale rate it
replaced, so a human transcribes every change. The script's job is to make
sure nobody has to notice on their own.

Both vendors publish Markdown versions of their pricing pages, so this reads
structured tables rather than scraping HTML. Columns are matched by header
name, never by position: a reordered table must not swap two rates. Each
vendor is read independently, so one broken page does not stop the other
from being compared.

Exit codes (DRIFT and BROKEN are bits, so both can be reported at once):
    0  no drift in any vendor page that could be reached
    1  drift found; the report names every disagreement
    2  a page could not be read, or the script crashed
    3  both: one vendor drifted and the other could not be read

BROKEN is deliberately distinct from DRIFT. Drift is news; a failed
extraction means part of this check has stopped working. A temporary outage
(a timeout, a 5xx, a 429) is neither, and is left for the next daily run.
"""

from __future__ import annotations

import json
import re
import sys
import traceback
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path

TABLE = Path(__file__).resolve().parent.parent / "src" / "llm_cost_governor" / "pricing.json"

ANTHROPIC_MD = "https://platform.claude.com/docs/en/about-claude/pricing.md"
OPENAI_MD = "https://developers.openai.com/api/docs/pricing.md"
OPENAI_MODEL_MD = "https://developers.openai.com/api/docs/models/{}.md"

DRIFT = 1
BROKEN = 2

# Our rate key -> the vendor's column header.
ANTHROPIC_COLUMNS = {
    "input": "Base input tokens", "cache_write": "5m cache writes",
    "cache_read": "Cache hits and refreshes", "output": "Output tokens",
}
# OpenAI splits its standard rates into two tables under one heading: models
# with short- and long-context rates, then models with a single rate. The same
# tables repeat under Batch, Flex and Fast headings, at different prices.
OPENAI_SECTION = "### Standard pricing data"
OPENAI_BANDED_COLUMNS = {
    "input": "Short context input", "cache_read": "Short context cached input",
    "cache_write": "Short context 30m write", "output": "Short context output",
    "long_input": "Long context input", "long_cache_read": "Long context cached input",
    "long_cache_write": "Long context 30m write", "long_output": "Long context output",
}
OPENAI_FLAT_COLUMNS = {
    "input": "Input", "cache_read": "Cached input", "output": "Output",
}

# Display name in the vendor table -> our model id. Anthropic's pricing page
# lists display names ("Claude Opus 5.5"); our keys are API ids.
ANTHROPIC_NAMES = {
    "Claude Fable 5.2": "claude-fable-5-2", "Claude Opus 5.6": "claude-opus-5-6",
    "Claude Sonnet 5.6": "claude-sonnet-5-6",
    "Claude Fable 5.1": "claude-fable-5-1", "Claude Fable 5": "claude-fable-5",
    "Claude Opus 5.5": "claude-opus-5-5", "Claude Opus 5": "claude-opus-5",
    "Claude Opus 4.8": "claude-opus-4-8", "Claude Opus 4.7": "claude-opus-4-7",
    "Claude Opus 4.6": "claude-opus-4-6", "Claude Opus 4.5": "claude-opus-4-5",
    "Claude Sonnet 5.5": "claude-sonnet-5-5", "Claude Sonnet 5": "claude-sonnet-5",
    "Claude Sonnet 4.6": "claude-sonnet-4-6", "Claude Sonnet 4.5": "claude-sonnet-4-5",
    "Claude Haiku 5.5": "claude-haiku-5-5", "Claude Haiku 4.5": "claude-haiku-4-5",
}

# Anthropic's own labels, in the name cell, for models not generally available:
# "Claude Opus 4 ([retired, except on ...](...))". A model we have no row for is
# reported unless Anthropic labels it this way; we keep no list of our own.
ANTHROPIC_UNAVAILABLE = re.compile(r"\(\[?((?:retired|limited availability)\b[^\]]*)", re.IGNORECASE)

# OpenAI's words, on a model's own page, for models being or already withdrawn.
OPENAI_UNAVAILABLE = {"deprecated", "shut down"}


class ExtractionFailed(RuntimeError):
    """The page no longer has the shape this script knows how to read."""


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "llm-cost-governor-drift-check"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def money(cell: str) -> float | None:
    """Parse a price cell.

    None when the cell carries no number — a bare ``-``. What that absence
    means depends on the column: no *charge* (so 0.0) in a cache-write
    column, but no *context band at all* in a long-context one. This
    function cannot tell them apart, so each caller decides.
    """
    m = re.search(r"\$\s*([0-9]+(?:\.[0-9]+)?)", cell.replace(",", ""))
    return float(m.group(1)) if m else None


def tables(md: str, first_header: str) -> Iterator[list[dict[str, str]]]:
    """Each Markdown table whose first header cell equals `first_header`.

    A table is a list of rows, and a row maps header -> cell. The header is
    matched exactly, not by prefix: a renamed column (``Modell``) must fail
    the check rather than quietly bind to the wrong table.
    """
    lines = md.splitlines()
    for i, line in enumerate(lines):
        if not line.startswith("|"):
            continue
        header = [c.strip() for c in line.strip("|").split("|")]
        if header[0] != first_header:
            continue
        if i + 1 >= len(lines) or set(lines[i + 1].replace("|", "").strip()) > set("-: "):
            continue
        rows = []
        for raw in lines[i + 2:]:
            if not raw.startswith("|"):
                break
            cells = [c.strip() for c in raw.strip("|").split("|")]
            if len(cells) != len(header):
                raise ExtractionFailed(
                    f"row {cells[0]!r} has {len(cells)} cells under {len(header)} headers"
                )
            rows.append(dict(zip(header, cells, strict=True)))
        if rows:
            yield rows


def find_table(md: str, first_header: str) -> list[dict[str, str]]:
    """The first table that `tables` finds; fails if there is none."""
    for rows in tables(md, first_header):
        return rows
    raise ExtractionFailed(f"no table whose first header cell is {first_header!r}")


def section(md: str, heading: str) -> str:
    """The text between the line `heading` and the next Markdown heading."""
    lines = md.splitlines()
    if heading not in lines:
        raise ExtractionFailed(f"no section headed {heading!r}")
    start = lines.index(heading) + 1
    end = next((i for i in range(start, len(lines)) if re.match(r"#{1,6} ", lines[i])), len(lines))
    return "\n".join(lines[start:end])


def read_rates(row: dict[str, str], columns: dict[str, str]) -> dict[str, float | None]:
    """Prices from one row, looked up by header name."""
    absent = [header for header in columns.values() if header not in row]
    if absent:
        raise ExtractionFailed(f"missing column(s) {absent}; the table has {list(row)}")
    return {key: money(row[header]) for key, header in columns.items()}


def anthropic_rates(md: str) -> dict[str, dict[str, float | None]]:
    """{model_id: {input, output, cache_write, cache_read}} from the vendor page.

    A model missing from ANTHROPIC_NAMES is kept under its display name, for
    main() to report, unless Anthropic labels it unavailable.
    """
    out: dict[str, dict[str, float | None]] = {}
    for row in find_table(md, "Model"):
        rates = read_rates(row, ANTHROPIC_COLUMNS)
        # The name cell may carry a markdown link or a parenthetical.
        name = re.sub(r"\s*[(\[].*$", "", row["Model"]).strip()
        model = ANTHROPIC_NAMES.get(name)
        if model is None:
            if label := ANTHROPIC_UNAVAILABLE.search(row["Model"]):
                print(f"Skipped {name}: Anthropic says \"{label[1]}\"")
            else:
                out[name] = rates  # reported even if its prices do not parse
            continue
        if any(v is None for v in rates.values()):
            continue
        # A tiered model (Haiku 5.5) has one line per tier, short prompts first.
        if model in out:
            out[model] |= {f"long_{key}": rate for key, rate in rates.items()}
        else:
            out[model] = rates
    # A parser that matches *some* names reports "no drift" for everything it
    # silently skipped. Demand near-full coverage so a changed page shape
    # surfaces as a failure rather than as false reassurance.
    expected = len(ANTHROPIC_NAMES)
    matched = len(out.keys() & set(ANTHROPIC_NAMES.values()))
    if matched < expected - 1:
        raise ExtractionFailed(
            f"matched only {matched} of {expected} known Anthropic models — "
            f"the table shape likely changed"
        )
    return out


def openai_rates(md: str) -> dict[str, dict[str, float | None]]:
    """Standard rates from both OpenAI tables: context-banded and flat."""
    out: dict[str, dict[str, float | None]] = {}
    seen = {"banded": False, "flat": False}
    for rows in tables(section(md, OPENAI_SECTION), "Model"):
        banded = any(header.startswith("Short context") for header in rows[0])
        seen["banded" if banded else "flat"] = True
        columns = OPENAI_BANDED_COLUMNS if banded else OPENAI_FLAT_COLUMNS
        for row in rows:
            # "gpt-5.5 (<272K context length)" -> "gpt-5.5"
            model = re.sub(r"\s*\(.*\)$", "", row["Model"])
            if model in out:
                # Keeping either row would hide the other one's rates.
                raise ExtractionFailed(f"OpenAI lists {model!r} more than once")
            out[model] = read_rates(row, columns)
    absent = [kind for kind, found in seen.items() if not found]
    if absent:
        raise ExtractionFailed(f"OpenAI standard section has no {' or '.join(absent)} table")
    if len(out) < 20:
        raise ExtractionFailed(
            f"OpenAI standard tables yielded only {len(out)} rows — shape likely changed"
        )
    return out


def bands(row: dict) -> list[tuple[str, dict]]:
    """Our row's rates per context band, with the vendor key prefix of each."""
    if "tiers" not in row:
        return [("", row)]
    return list(zip(("", "long_"), row["tiers"], strict=True))


Rates = dict[str, dict[str, float | None]]


def read_vendor(url: str, parse: Callable[[str], Rates]) -> Rates | None:
    """One vendor's rates, or None if its page is temporarily unreachable.

    Raises ExtractionFailed when the page cannot be read and retrying the
    next day will not help. That includes a 404 or 403: a page that has moved or
    blocks us would otherwise count as "no news" every day.
    """
    try:
        return parse(fetch(url))
    except urllib.error.HTTPError as exc:
        if 400 <= exc.code < 500 and exc.code not in (408, 429):
            raise ExtractionFailed(f"HTTP {exc.code} from {url}") from exc
        reason: Exception = exc
    except (urllib.error.URLError, TimeoutError) as exc:
        reason = exc
    print(f"{url} unreachable ({reason}); treating as no-news", file=sys.stderr)
    return None


def openai_status(model: str) -> str | None:
    """The status OpenAI's own page gives a model, such as "Shut down".

    None if the page cannot be read or states no status, as for a current model.
    That never fails the check: callers report the model when in doubt.
    """
    try:
        md = fetch(OPENAI_MODEL_MD.format(model))
    except (urllib.error.URLError, TimeoutError):
        return None
    m = re.search(r"^Status: (.+)$", md, re.MULTILINE)
    return m[1].strip() if m else None


def main() -> int:
    table = json.loads(TABLE.read_text())
    findings: list[str] = []
    status = 0

    read: dict[str, Rates] = {}
    for provider, url, parse in (
        ("anthropic", ANTHROPIC_MD, anthropic_rates),
        ("openai", OPENAI_MD, openai_rates),
    ):
        try:
            rates = read_vendor(url, parse)
        except ExtractionFailed as exc:
            print(f"EXTRACTION FAILED ({provider}): {exc}", file=sys.stderr)
            print(f"No {provider} rates were compared, and none will be until "
                  f"this is repaired.", file=sys.stderr)
            status |= BROKEN
            continue
        if rates is not None:
            read[provider] = rates
    anth, oai = read.get("anthropic", {}), read.get("openai", {})

    # A model we price but cannot find on its vendor's page is never compared.
    # Report it, so a relabelled model is not mistaken for one that agrees.
    # Chat models only: embeddings are priced in a table this does not read.
    for model, row in table.items():
        provider = row["provider"]
        if row["capability"] == "chat" and provider in read and model not in read[provider]:
            said = openai_status(model) if provider == "openai" else None
            why = f'OpenAI says "{said}"' if said else "renamed or retired?"
            findings.append(f"  {model:26} {'not found':16} not on the vendor page ({why})")

    # The reverse: a model Anthropic prices that this script has never heard of.
    # Calls to it cost $0 in our books until it has a row.
    unknown = [m for m in anth if m not in ANTHROPIC_NAMES.values()]
    for name in unknown:
        findings.append(
            f"  {name:26} {'new model':16} no row in our table; add one and map it in "
            f"ANTHROPIC_NAMES"
        )
    # Same for OpenAI, whose pricing table has no labels: the status is on each
    # model's own page. If that page can't be read, report the model.
    for model in (m for m in oai if m not in table):
        said = openai_status(model)
        if said and said.lower() in OPENAI_UNAVAILABLE:
            print(f'Skipped {model}: OpenAI says "{said}"')
        else:
            findings.append(f"  {model:26} {'new model':16} no row in our table; add one")

    # Rates only: the prompt length at which a tier starts is not compared.
    for model, row in table.items():
        vendor = anth.get(model) or oai.get(model)
        if vendor is None:
            continue
        for prefix, ours in bands(row):
            for key in ("input", "output", "cache_write", "cache_read"):
                mine, theirs, label = ours[key], vendor.get(prefix + key), prefix + key
                if theirs is None:
                    # The vendor shows no number for this charge. Agreement when
                    # we also charge nothing; otherwise worth a look, rather than
                    # the silent skip that would hide a real difference.
                    if mine != 0:
                        findings.append(
                            f"  {model:26} {label:16} ours ${mine:<9} vendor lists no rate"
                        )
                elif abs(mine - theirs) > 1e-9:
                    findings.append(f"  {model:26} {label:16} ours ${mine:<9} vendor ${theirs}")

    # A model the vendor prices in two context bands, which our row flattens
    # to one, is understated above the threshold — the Haiku 5.5 shape.
    for model, row in table.items():
        v = anth.get(model) or oai.get(model)
        if not v or "tiers" in row:
            continue
        long_in = v.get("long_input")
        # A '-' in the long columns means the model has no long-context band,
        # not that it is free there — so require a real, differing rate.
        if long_in and v["input"] and long_in != v["input"]:
            findings.append(
                f"  {model:26} {'long-context':16} vendor charges more for long prompts: "
                f"in ${v['input']}->{v['long_input']}, out ${v['output']}->{v['long_output']}; "
                f"our row is flat"
            )

    if findings:
        print("PRICING DRIFT\n")
        print("\n".join(sorted(set(findings))))
    if findings:
        status |= DRIFT
    elif read:
        print(f"No drift: every row found matches its vendor page "
              f"(compared: {', '.join(read)}).")
    else:
        print("Nothing compared: no vendor page could be read.")
    return status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 — Python would exit 1, which means DRIFT
        traceback.print_exc()
        sys.exit(BROKEN)
