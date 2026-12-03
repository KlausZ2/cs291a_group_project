from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DOMAINS = ("Beauty", "Sports_and_Outdoors", "Toys_and_Games")


def item_text(record: dict, max_description_chars: int = 1200) -> str:
    """Create the textual view used by the semantic tokenizer and alignment."""
    title = str(record.get("title") or record["asin"])
    brand = str(record.get("brand") or "")
    categories = record.get("categories") or []
    if not isinstance(categories, list):
        categories = [str(categories)]
    description = record.get("description") or ""
    if isinstance(description, list):
        description = " ".join(map(str, description))
    description = str(description)[:max_description_chars]
    fields = [
        f"Title: {title}",
        f"Brand: {brand}" if brand else "",
        f"Categories: {' > '.join(map(str, categories))}" if categories else "",
        f"Description: {description}" if description else "",
    ]
    return "\n".join(field for field in fields if field)


def read_sequence_file(path: str | Path) -> list[tuple[str, list[str]]]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if parts:
                rows.append((parts[0], parts[1:]))
    return rows


def load_metadata(data_dir: str | Path, domains: Iterable[str] = DOMAINS) -> dict[str, dict]:
    """Load a union catalog and remember every domain containing each ASIN."""
    data_dir = Path(data_dir)
    records: dict[str, dict] = {}
    for domain in domains:
        path = data_dir / "metadata" / f"{domain}.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run `python extract_metadata.py` first."
            )
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                asin = row["asin"]
                if asin not in records:
                    records[asin] = row
                    records[asin]["domains"] = []
                if domain not in records[asin]["domains"]:
                    records[asin]["domains"].append(domain)
    return records


@dataclass(frozen=True)
class TokenLayout:
    base_vocab_size: int
    num_layers: int
    codebook_size: int
    max_collision: int
    begin_index: int = 0
    end_index: int = 1

    @property
    def code_offset(self) -> int:
        return 2

    @property
    def collision_offset(self) -> int:
        return self.code_offset + self.num_layers * self.codebook_size

    @property
    def num_itemic_tokens(self) -> int:
        return self.collision_offset + self.max_collision

    @property
    def begin_id(self) -> int:
        return self.base_vocab_size + self.begin_index

    @property
    def end_id(self) -> int:
        return self.base_vocab_size + self.end_index

    def code_index(self, layer: int, code: int) -> int:
        return self.code_offset + layer * self.codebook_size + code

    def code_id(self, layer: int, code: int) -> int:
        return self.base_vocab_size + self.code_index(layer, code)

    def collision_index(self, collision: int) -> int:
        return self.collision_offset + collision

    def collision_id(self, collision: int) -> int:
        return self.base_vocab_size + self.collision_index(collision)

    def sid_ids(self, codes: list[int], collision: int) -> list[int]:
        return [
            self.begin_id,
            *(self.code_id(layer, code) for layer, code in enumerate(codes)),
            self.collision_id(collision),
            self.end_id,
        ]

    def token_names(self) -> list[str]:
        names = ["<|sid_begin|>", "<|sid_end|>"]
        names.extend(
            f"<|sid_{layer}_{code}|>"
            for layer in range(self.num_layers)
            for code in range(self.codebook_size)
        )
        names.extend(f"<|sid_collision_{i}|>" for i in range(self.max_collision))
        return names

    @classmethod
    def from_dict(cls, value: dict) -> "TokenLayout":
        keys = ("base_vocab_size", "num_layers", "codebook_size", "max_collision")
        return cls(**{key: int(value[key]) for key in keys})

    def to_dict(self) -> dict:
        return {
            "base_vocab_size": self.base_vocab_size,
            "num_layers": self.num_layers,
            "codebook_size": self.codebook_size,
            "max_collision": self.max_collision,
            "num_itemic_tokens": self.num_itemic_tokens,
            "token_names": self.token_names(),
        }


class SIDCatalog:
    def __init__(self, payload: dict):
        self.payload = payload
        self.layout = TokenLayout.from_dict(payload["layout"])
        self.items = payload["items"]
        self.by_asin = {row["asin"]: row for row in self.items}
        self.domain_items = {
            domain: [row for row in self.items if domain in row["domains"]]
            for domain in DOMAINS
        }

    @classmethod
    def load(cls, path: str | Path) -> "SIDCatalog":
        with open(path, encoding="utf-8") as handle:
            return cls(json.load(handle))

    def sid_ids(self, asin: str) -> list[int]:
        row = self.by_asin[asin]
        return self.layout.sid_ids(row["codes"], row["collision"])

    def sid_indices(self, asin: str) -> list[int]:
        return [token_id - self.layout.base_vocab_size for token_id in self.sid_ids(asin)]

    def item_key(self, asin: str) -> tuple[int, ...]:
        row = self.by_asin[asin]
        return (*row["codes"], row["collision"])

    def domain_trie(self, domain: str) -> tuple[dict[tuple[int, ...], set[int]], dict[tuple[int, ...], str]]:
        """Return valid next codes and the final code-to-ASIN lookup."""
        valid: dict[tuple[int, ...], set[int]] = {}
        final: dict[tuple[int, ...], str] = {}
        for row in self.domain_items[domain]:
            values = [*row["codes"], row["collision"]]
            for depth, value in enumerate(values):
                valid.setdefault(tuple(values[:depth]), set()).add(value)
            final[tuple(values)] = row["asin"]
        return valid, final
