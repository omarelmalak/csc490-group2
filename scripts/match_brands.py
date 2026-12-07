#!/usr/bin/env python3
"""Match-specific brand list from Wikipedia kit/sponsor tables.

Inference-time prior only — does **not** train logo_classifier. Scrapes each
club's "Kit suppliers and shirt sponsors" wikitable for a season, then maps
those brand names onto the classifier vocabulary so softmax is restricted to
that subset for a real match video.

Inputs
------
clubs          Wikipedia page titles, e.g. ["Atlético Madrid", "Real Madrid CF"]
season         Season string, e.g. "2023-24" (tables are season-indexed)
extra_brands   Optional brands to always include (overlays, missed wiki rows)
manual_brands  Optional full override list (skips wiki when non-empty)

Outputs
-------
list[dict] with keys brand / role / source
optional logos/ PNGs if fetch_logos=True
JSON dump via save_brands_json()

Example
-------
python scripts/match_brands.py \\
  --clubs "Atlético Madrid" "Real Madrid CF" \\
  --season 2023-24 \\
  --extra-brands "ea sports" \\
  --out outputs/match_brands.json
"""

from __future__ import annotations

import argparse
import io
import json
import re
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (research; jersey-logo-pipeline/match-brands)"}
SESSION = requests.Session()
SESSION.headers.update(UA)
API = "https://en.wikipedia.org/w/api.php"

# Specific columns before generic "sponsor" (sleeve/back before shirt).
ROLE_BY_HEADER = [
    (r"kit\s*(manufacturer|supplier)", "kit"),
    (r"\(?\s*back\s*\)?|\bback\b", "shirt_back"),
    (r"\(?\s*sleeve\s*\)?|sleeve\s*sponsor", "sleeve"),
    (r"\(?\s*front\s*\)?|\bfront\b", "shirt"),
    (r"shorts?\s*sponsor|\bshorts\b", "shorts"),
    (r"^shirt\s*sponsor$", "shirt"),
    (r"sponsor", "shirt"),
]

# Brand name -> Wikipedia page title for optional logo fetch.
PAGE_TITLES = {
    "adidas": "Adidas",
    "nike": "Nike, Inc.",
    "emirates": "Emirates (airline)",
    "fly emirates": "Emirates (airline)",
    "riyadh air": "Riyadh Air",
    "mahou": "Mahou-San Miguel",
    "ea sports": "EA Sports",
    "ea fc": "EA Sports",
    "electronic arts": "Electronic Arts",
    "spotify": "Spotify",
    "puma": "Puma (brand)",
    "hyundai": "Hyundai Motor Company",
    "barclays": "Barclays",
    "qatar airways": "Qatar Airways",
    "etihad": "Etihad Airways",
    "mastercard": "Mastercard",
    "visa": "Visa Inc.",
    "coca cola": "Coca-Cola",
    "samsung": "Samsung Electronics",
    "sony": "Sony",
    "under armour": "Under Armour",
}


def normalize_brand_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def api(params: dict, tries: int = 4) -> dict:
    for k in range(tries):
        try:
            r = SESSION.get(API, params=params, timeout=40)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503):
                time.sleep(2 + 2 * k)
                continue
            return {}
        except Exception:
            time.sleep(1.5 + k)
    return {}


def page_html(page: str) -> str:
    j = api(
        {
            "action": "parse",
            "page": page,
            "prop": "text",
            "format": "json",
            "formatversion": 2,
            "redirects": 1,
        }
    )
    if "error" in j:
        print(f"  [wiki] {page}: {j['error'].get('info', '')[:80]}")
        return ""
    return j.get("parse", {}).get("text", "") or ""


def sanitize_html(html: str) -> str:
    """Fix dirty rowspan/colspan values that break pandas.read_html."""
    return re.sub(
        r'(rowspan|colspan)\s*=\s*"(\d+)\s*;?\s*"',
        r'\1="\2"',
        html,
        flags=re.I,
    )


def strip_footnotes(s) -> str:
    s = re.sub(r"\[\s*\d+\s*\]", "", str(s))
    s = re.sub(r"\s+", " ", s)
    return s.strip(" ,;")


def role_of(colname) -> str | None:
    c = str(colname).lower()
    for pat, role in ROLE_BY_HEADER:
        if re.search(pat, c):
            return role
    return None


def normalize_season(s: str) -> str:
    s = str(s).lower()
    s = s.replace("–", "-").replace("—", "-").replace("−", "-")
    s = re.sub(r"\s+", "", s)
    return s.replace("present", "").replace("current", "")


def season_bounds(cell) -> tuple[int | None, int | None]:
    s = normalize_season(cell)
    m = re.match(r"^(\d{4})[-/](\d{4})$", s)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.match(r"^(\d{4})[-/](\d{2})$", s)
    if m:
        return int(m.group(1)), int(m.group(1)[:2] + m.group(2))
    m = re.match(r"^(\d{4})-$", s)
    if m:
        return int(m.group(1)), 9999
    m = re.match(r"^(\d{4})$", s)
    if m:
        return int(m.group(1)), int(m.group(1)) + 1
    return None, None


def pick_row(table: pd.DataFrame, season: str):
    pcol = next(
        (
            c
            for c in table.columns
            if re.search(r"period|season", str(c).lower())
        ),
        None,
    )
    if pcol is None or not season:
        return table.iloc[-1], "last row"
    want_start, _ = season_bounds(season)
    if want_start is None:
        return table.iloc[-1], f"unparsed season {season!r}"
    for _, r in table[::-1].iterrows():
        a, b = season_bounds(r[pcol])
        if a is not None and a <= want_start < b:
            return r, f"season {season} (table={strip_footnotes(r[pcol])})"
    return table.iloc[-1], f"last row (no cover for {season})"


def club_sponsor_proposal(page: str, season: str) -> list[tuple[str, str]]:
    html = page_html(page)
    if not html:
        return []
    for tag, h in (("raw", html), ("sanitized", sanitize_html(html))):
        try:
            tables = pd.read_html(io.StringIO(h))
        except Exception:
            continue
        for t in tables:
            roles = {c: role_of(c) for c in t.columns}
            if not any(roles.values()) or len(t) < 2:
                continue
            row, why = pick_row(t, season)
            print(f"  [{tag}] {page}: hit table ({len(t)} rows) | {why}")
            prop = []
            for c, v in row.items():
                role = roles.get(c)
                brand = strip_footnotes(v)
                if (
                    role
                    and brand
                    and brand.lower() not in ("nan", "none", "")
                    and not re.fullmatch(r"[\d\W]+", brand)
                ):
                    prop.append((brand, role))
            return prop
        break
    return []


def add_sponsor(sponsors: dict, brand: str, role: str, source: str) -> None:
    b = " ".join(str(brand).split()).strip()
    if not b or len(b) > 40:
        return
    for part in re.split(r"\s*(?:/|&|,|;|\band\b)\s*", b):
        part = part.strip()
        if len(part) < 2:
            continue
        key = part.lower()
        if key in sponsors:
            continue
        sponsors[key] = {"brand": part, "role": role, "source": source}


def scrape_match_sponsors(
    clubs: Iterable[str],
    season: str,
    extra_brands: Iterable[str] | None = None,
    manual_brands: Iterable[str] | None = None,
) -> list[dict]:
    """Return [{brand, role, source}, ...] for the match."""
    sponsors: dict[str, dict] = {}
    manual = list(manual_brands or [])
    if manual:
        for b in manual:
            add_sponsor(sponsors, b, "manual", "manual")
        return list(sponsors.values())

    print(f"== Wikipedia sponsors | season={season} | clubs={list(clubs)} ==")
    for page in clubs:
        prop = club_sponsor_proposal(page, season)
        if not prop:
            print(f"  {page}: no table parsed")
        for brand, role in prop:
            print(f"  -> {brand!r} role={role} (wiki:{page})")
            add_sponsor(sponsors, brand, role, "wiki:" + page)

    for b in extra_brands or []:
        add_sponsor(sponsors, b, "other", "extra")

    out = list(sponsors.values())
    print(f"== final brand list ({len(out)}) ==")
    for v in out:
        print(f"  {v['brand']:<20} role={v['role']:<10} from={v['source']}")
    return out


def resolve_allowed_class_ids(
    brands: list[dict] | list[str],
    idx_to_class: dict[int, str],
    other_key: str | None = None,
    min_key_len: int = 3,
) -> tuple[list[int], dict[str, str | None]]:
    """Map scraped brands onto logo_classifier class indices.

    Matching: normalized key equality, then substring either way.
    Returns (allowed_ids, {query_brand: matched_class_or_None}).
    """
    class_by_key = {normalize_brand_key(n): (i, n) for i, n in idx_to_class.items()}
    queries = []
    for b in brands:
        if isinstance(b, dict):
            queries.append(b["brand"])
        else:
            queries.append(str(b))

    allowed: set[int] = set()
    mapping: dict[str, str | None] = {}
    for q in queries:
        qk = normalize_brand_key(q)
        hit = None
        if qk in class_by_key:
            hit = class_by_key[qk]
        else:
            # substring search over vocab (prefer longer class keys)
            cands = []
            for ck, (ci, cn) in class_by_key.items():
                if len(ck) < min_key_len:
                    continue
                if qk in ck or ck in qk:
                    cands.append((len(ck), ci, cn))
            if cands:
                cands.sort(reverse=True)
                hit = (cands[0][1], cands[0][2])
        if hit is None:
            mapping[q] = None
            print(f"  [map] no classifier class for {q!r}")
        else:
            allowed.add(hit[0])
            mapping[q] = hit[1]
            print(f"  [map] {q!r} -> {hit[1]!r} (id={hit[0]})")

    if other_key:
        for i, n in idx_to_class.items():
            if n == other_key or normalize_brand_key(n) == normalize_brand_key(other_key):
                allowed.add(i)
                break

    return sorted(allowed), mapping


def save_brands_json(brands: list[dict], path: Path, mapping: dict | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"brands": brands, "class_mapping": mapping or {}}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Scrape Wikipedia match sponsors → brand JSON")
    p.add_argument("--clubs", nargs="+", required=True, help="Wikipedia club page titles")
    p.add_argument("--season", required=True, help="e.g. 2023-24")
    p.add_argument("--extra-brands", nargs="*", default=[])
    p.add_argument("--manual-brands", nargs="*", default=[], help="If set, skip wiki and use only these")
    p.add_argument("--out", type=Path, default=Path("outputs/match_brands.json"))
    args = p.parse_args()

    brands = scrape_match_sponsors(
        args.clubs, args.season, args.extra_brands, args.manual_brands
    )
    if not brands:
        raise SystemExit("No brands found — check club titles / season / --manual-brands")
    save_brands_json(brands, args.out)


if __name__ == "__main__":
    main()
