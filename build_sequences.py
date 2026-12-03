"""Build time-sorted user interaction sequences from Amazon Reviews 2014.

Reads data/reviews_<Domain>_5.json.gz, groups records by reviewerID, sorts each
user's records by unixReviewTime, and writes one line per user:

    <reviewerID> <asin_1> <asin_2> ... <asin_n>   (earliest -> latest)

Output: data/sequential/<domain>.txt
"""

import gzip
import json
import os
from collections import defaultdict

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUT_DIR = os.path.join(DATA_DIR, "sequential")

DOMAINS = {
    "Beauty": "reviews_Beauty_5.json.gz",
    "Sports_and_Outdoors": "reviews_Sports_and_Outdoors_5.json.gz",
    "Toys_and_Games": "reviews_Toys_and_Games_5.json.gz",
}


def build_sequences(reviews_path):
    user_items = defaultdict(list)  # reviewerID -> [(unixReviewTime, asin)]
    n_records = 0
    with gzip.open(reviews_path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            user_items[rec["reviewerID"]].append(
                (rec["unixReviewTime"], rec["asin"])
            )
            n_records += 1
    return user_items, n_records


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for domain, filename in DOMAINS.items():
        path = os.path.join(DATA_DIR, filename)
        user_items, n_records = build_sequences(path)

        out_path = os.path.join(OUT_DIR, f"{domain}.txt")
        lengths = []
        with open(out_path, "w", encoding="utf-8") as out:
            for user, items in user_items.items():
                items.sort(key=lambda x: x[0])  # earliest -> latest
                seq = [asin for _, asin in items]
                lengths.append(len(seq))
                out.write(user + " " + " ".join(seq) + "\n")

        lengths.sort()
        print(
            f"{domain}: {n_records} records, {len(user_items)} users, "
            f"avg seq len {sum(lengths)/len(lengths):.1f}, "
            f"min {lengths[0]}, median {lengths[len(lengths)//2]}, "
            f"max {lengths[-1]} -> {out_path}"
        )


if __name__ == "__main__":
    main()
