"""Extract item metadata for items that appear in the user sequences.

The 2014 Amazon meta files are Python dict literals (single quotes), not strict
JSON, so lines are parsed with ast.literal_eval.

Only items present in data/sequential/<domain>.txt are kept. Output is one
JSON object per line:

    {"asin": ..., "title": ..., "description": ..., "categories": [...], "brand": ...}

Output: data/metadata/<domain>.jsonl
"""

import ast
import gzip
import os

BASE_DIR = os.path.join(os.path.dirname(__file__), "data")
SEQ_DIR = os.path.join(BASE_DIR, "sequential")
OUT_DIR = os.path.join(BASE_DIR, "metadata")

DOMAINS = {
    "Beauty": "meta_Beauty.json.gz",
    "Sports_and_Outdoors": "meta_Sports_and_Outdoors.json.gz",
    "Toys_and_Games": "meta_Toys_and_Games.json.gz",
}


def load_item_set(domain):
    items = set()
    with open(os.path.join(SEQ_DIR, f"{domain}.txt"), encoding="utf-8") as f:
        for line in f:
            items.update(line.split()[1:])
    return items


def flatten_categories(categories):
    # categories is a list of paths, e.g. [["Beauty", "Makeup", "Face"]]
    seen, flat = set(), []
    for path in categories or []:
        for name in path:
            if name not in seen:
                seen.add(name)
                flat.append(name)
    return flat


def main():
    import json

    os.makedirs(OUT_DIR, exist_ok=True)
    for domain, filename in DOMAINS.items():
        wanted = load_item_set(domain)
        found = {}
        path = os.path.join(BASE_DIR, filename)
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = ast.literal_eval(line)
                except (SyntaxError, ValueError):
                    continue
                asin = rec.get("asin")
                if asin in wanted and asin not in found:
                    found[asin] = {
                        "asin": asin,
                        "title": rec.get("title") or "",
                        "description": rec.get("description") or "",
                        "categories": flatten_categories(rec.get("categories")),
                        "brand": rec.get("brand") or "",
                    }

        out_path = os.path.join(OUT_DIR, f"{domain}.jsonl")
        with open(out_path, "w", encoding="utf-8") as out:
            for asin in sorted(found):
                out.write(json.dumps(found[asin], ensure_ascii=False) + "\n")

        missing = len(wanted) - len(found)
        print(
            f"{domain}: {len(found)}/{len(wanted)} items have metadata "
            f"({missing} missing) -> {out_path}"
        )


if __name__ == "__main__":
    main()
