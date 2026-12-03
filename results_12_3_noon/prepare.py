"""Build auditable catalog attributes and prefix-specific substitute labels."""
from __future__ import annotations

import argparse
import ast
import gzip
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from onerec.catalog import DOMAINS, read_sequence_file

ROOT = Path(__file__).resolve().parent
UNKNOWN = "unknown"
MISSING_BRANDS = {"", "unknown", "generic", "unbranded", "not available", "n a", "none", "no brand"}
SCENTS = ("lavender", "citrus", "orange", "lemon", "lime", "grapefruit", "vanilla",
          "rose", "jasmine", "coconut", "mint", "peppermint", "eucalyptus", "almond",
          "cherry blossom", "sandalwood", "mango", "peach", "strawberry", "floral",
          "lilac", "rosemary", "chamomile", "cinnamon", "melon", "honeysuckle")
NAMES = "|".join(sorted(SCENTS, key=len, reverse=True))
UNSCENTED = re.compile(r"\b(?:fragrance[\s-]*free|scent[\s-]*free|unscented|non[\s-]*scented|without (?:added )?fragrance|no added fragrance)\b")
EXPLICIT = re.compile(rf"\b({NAMES})[\s-]+(?:scent(?:ed)?|fragrance|aroma)\b|\b(?:scent(?:ed)?|fragrance|aroma)\s*(?:of|with|in|:)\s*({NAMES})\b")
ALIASES = {"l oreal paris": "l oreal", "loreal paris": "l oreal", "loreal": "l oreal",
           "o p i": "opi", "nyx professional makeup": "nyx"}


def normalize(s):
    s = unicodedata.normalize("NFKD", html.unescape(str(s or ""))).casefold()
    s = "".join(c for c in s if not unicodedata.combining(c))
    return " ".join(re.findall(r"[^\W_]+", s))


def scent(title, desc):
    for source, value in (("title", title), ("description", desc)):
        text = html.unescape(str(value)).casefold()
        free = UNSCENTED.search(text)
        values = {a or b for a, b in EXPLICIT.findall(text)}
        if free:
            values.add("unscented")
        if values:
            return (next(iter(values)), source) if len(values) == 1 else (UNKNOWN, "ambiguous")
    return UNKNOWN, "missing"


COLORS = "black|white|blue|red|green|yellow|orange|purple|pink|brown|gray|grey|silver|gold|navy|teal"
COLOR_TAG = re.compile(rf"\bcolou?r\s*[:=]\s*({COLORS})\b(?!\s*[/&+])")
COLOR_VARIANT = re.compile(rf"(?:,\s*|\(\s*)({COLORS})\s*\)?\s*$")


def color(title, desc):
    for source, text in (("title", title), ("description", desc)):
        text = html.unescape(str(text)).casefold()
        values = set(COLOR_TAG.findall(text))
        if source == "title":
            values.update(COLOR_VARIANT.findall(text))
        if values:
            values = {"gray" if v == "grey" else v for v in values}
            return (next(iter(values)), source) if len(values) == 1 else (UNKNOWN, "ambiguous")
    return UNKNOWN, "missing"


def get_catalog(data, domain, wanted):
    records = {}
    asin_field = re.compile(r"""['"]asin['"]\s*:\s*['"]([0-9A-Z]{10})['"]""")
    with gzip.open(data / f"meta_{domain}.json.gz", "rt", encoding="utf-8") as source:
        for line in source:
            match = asin_field.search(line)
            if match and match[1] in wanted and match[1] not in records:
                row = ast.literal_eval(line)
                records[row["asin"]] = row
    known = Counter(normalize(r.get("brand")) for r in records.values() if r.get("brand"))
    # Only infer a missing brand from an observed, repeated name at the beginning of a title.
    usable = {b for b, n in known.items() if n >= 2 and len(b) >= 4 and b not in
              ("beauty", "generic", "unknown", "unbranded", "professional", "natural")}
    attrs = {}
    for asin in sorted(wanted):
        r = records.get(asin, {})
        title = r.get("title") or ""
        brand = normalize(r.get("brand"))
        if brand in MISSING_BRANDS:
            brand = ""
        brand_source = "metadata" if brand else "missing"
        if not brand:
            words = normalize(title).split()
            brand = next((b for n in range(min(8, len(words)), 0, -1)
                          if (b := " ".join(words[:n])) in usable), "")
            if brand:
                brand_source = "title"
        brand = ALIASES.get(brand, brand) or UNKNOWN
        paths = sorted({tuple(p) for p in r.get("categories", [])
                        if len(p) >= 3 and p[0] == {"Beauty": "Beauty", "Sports_and_Outdoors": "Sports & Outdoors", "Toys_and_Games": "Toys & Games"}[domain]})
        value, source = scent(title, r.get("description", "")) if domain == "Beauty" else (UNKNOWN, "missing")
        shade, shade_source = color(title, r.get("description", "")) if domain != "Beauty" else (UNKNOWN, "missing")
        attrs[asin] = dict(asin=asin, brand=brand, brand_source=brand_source, scent=value,
                           color=shade, color_source=shade_source,
                           scent_source=source, categories=paths, title=title)
    return attrs


def retrieve(attrs):
    # Title similarity within a full leaf path. Require positive lexical evidence.
    groups = defaultdict(list)
    for i, r in enumerate(attrs.values()):
        for path in r["categories"]:
            groups[tuple(path)].append(i)
    asins = list(attrs)
    docs = []
    for r in attrs.values():
        title = normalize(r["title"])
        title = re.sub(r"\b\d+(?:\s+\d+)?\s*(?:fl oz|oz|ounce[s]?|ml|count|pack)\b", " ", title)
        docs.append(title)
    matrix = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True,
                             dtype=np.float32).fit_transform(docs)
    candidates = defaultdict(dict)
    for ids in groups.values():
        if len(ids) < 2:
            continue
        local = matrix[ids]
        sims = (local @ local.T).tocsr()
        for j, i in enumerate(ids):
            a, b = sims.indptr[j:j + 2]
            choices = sorted(((float(v), asins[ids[k]]) for k, v in zip(sims.indices[a:b], sims.data[a:b])
                              if j != k and v >= 0.08), key=lambda pair: (-pair[0], pair[1]))
            for score, other in choices[:2]:
                candidates[asins[i]][other] = score
    return {s: sorted(candidates[s].items(), key=lambda p: (-p[1], p[0]))[:2] for s in asins}


def contextual(history, target, attrs, choices):
    if not choices:
        return [], []
    y = attrs[target]
    paths = set(map(tuple, y["categories"]))
    recent = []
    for item in reversed(history):
        if paths.intersection(map(tuple, attrs[item]["categories"])):
            recent.append(item)
            if len(recent) == 5:
                break
    votes = []
    for key in ("brand", "scent", "color"):
        val = y.get(key, UNKNOWN)
        if val == UNKNOWN or sum(attrs[i][key] == val for i in recent) < 2:
            continue
        matches = [attrs[i][key] == val for i, _ in choices]
        if any(matches) and not all(matches):
            votes.append(key)
    # A substitute matching one or both supported attributes receives one 3x boost.
    scores = [base * (3 if any(attrs[i][k] == y[k] for k in votes) else 1) for i, base in choices]
    return [(i, w / sum(scores)) for (i, _), w in zip(choices, scores)], votes


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare(domain):
    data = Path("data")
    out = ROOT / "data" / domain
    out.mkdir(parents=True, exist_ok=True)
    wanted = {asin for _, items in read_sequence_file(data / "sequential" / f"{domain}.txt") for asin in items}
    attrs = get_catalog(data, domain, wanted)
    candidates = retrieve(attrs)
    stats = dict(domain=domain, items=len(attrs), known_brand=sum(r["brand"] != UNKNOWN for r in attrs.values()),
                 known_scent=sum(r["scent"] != UNKNOWN for r in attrs.values()),
                 known_color=sum(r["color"] != UNKNOWN for r in attrs.values()),
                 known_category=sum(bool(r["categories"]) for r in attrs.values()),
                 with_candidates=sum(bool(c) for c in candidates.values()), train_prefixes=0,
                 soft_eligible=0, context_changed=0)
    with (out / "attributes.jsonl").open("w") as f:
        for asin, r in attrs.items():
            f.write(json.dumps({**r, "base_candidates": candidates[asin]}, ensure_ascii=False) + "\n")
    vote_counts = Counter()
    with (out / "train_labels.jsonl").open("w") as f:
        for user, seq in read_sequence_file(data / "splits" / domain / "train.txt"):
            for j in range(1, len(seq)):
                # Same history window as the recommendation model.
                probs, votes = contextual(seq[max(0, j - 20):j], seq[j], attrs, candidates[seq[j]])
                f.write(json.dumps([user, j, seq[j], probs, votes], separators=(",", ":")) + "\n")
                stats["train_prefixes"] += 1
                stats["soft_eligible"] += bool(probs)
                stats["context_changed"] += bool(votes)
                vote_counts.update(votes)
    stats["votes_by_attribute"] = dict(vote_counts)
    dump(out / "summary.json", stats)
    print(stats, flush=True)


def write_attribute_table():
    """Publish one row per ASIN; keep same-domain retrieval pools and metadata provenance."""
    items = {}
    for domain in DOMAINS:
        with (ROOT / "data" / domain / "attributes.jsonl").open() as rows:
            for line in rows:
                row = json.loads(line)
                asin = row["asin"]
                item = items.setdefault(asin, {"asin": asin, "title": row["title"], "domains": {}})
                view = {"categories": row["categories"], "base_candidates": row["base_candidates"]}
                for key in ("brand", "scent", "color"):
                    source = key + "_source"
                    view[source] = row[source]
                    if key not in item or item[key] == UNKNOWN:
                        item[key] = row[key]
                    elif row[key] != UNKNOWN and row[key] != item[key]:
                        view[key] = row[key]
                item["domains"][domain] = view
    out = ROOT / "data" / "attributes.jsonl"
    tmp = out.with_suffix(".pending")
    with tmp.open("w") as f:
        for asin in sorted(items):
            f.write(json.dumps(items[asin], ensure_ascii=False) + "\n")
    tmp.replace(out)
    return len(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("domains", nargs="*", default=list(DOMAINS))
    domains = parser.parse_args().domains
    for dom in domains:
        prepare(dom)
    if set(domains) == set(DOMAINS):
        write_attribute_table()
