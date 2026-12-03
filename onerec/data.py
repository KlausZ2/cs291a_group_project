from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from .catalog import SIDCatalog, read_sequence_file


def encode_plain(tokenizer, text: str, max_length: int | None = None) -> list[int]:
    kwargs = {"add_special_tokens": False}
    if max_length is not None:
        kwargs.update(truncation=True, max_length=max_length)
    return tokenizer.encode(text, **kwargs)


def add_bos(tokenizer, ids: list[int]) -> list[int]:
    bos = tokenizer.bos_token_id
    return ([bos] if bos is not None else []) + ids


def supervised_sequence(prompt: list[int], target: list[int]) -> dict[str, list[int]]:
    return {
        "input_ids": prompt + target,
        "labels": [-100] * len(prompt) + target,
    }


class AlignmentDataset(Dataset):
    """Bidirectional itemic/text alignment: SID->caption and caption->SID."""

    def __init__(
        self,
        catalog: SIDCatalog,
        tokenizer,
        item_indices: list[int] | None = None,
        max_caption_tokens: int = 96,
    ):
        self.catalog = catalog
        self.tokenizer = tokenizer
        self.item_indices = item_indices or list(range(len(catalog.items)))
        self.max_caption_tokens = max_caption_tokens

    def __len__(self) -> int:
        return len(self.item_indices) * 2

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        row = self.catalog.items[self.item_indices[index // 2]]
        sid = self.catalog.sid_ids(row["asin"])
        caption = encode_plain(
            self.tokenizer, row["text"], max_length=self.max_caption_tokens
        )
        if index % 2 == 0:
            prompt = add_bos(
                self.tokenizer,
                encode_plain(
                    self.tokenizer,
                    "User: Describe the product represented by this item ID.\nItem ID: ",
                )
                + sid
                + encode_plain(self.tokenizer, "\nAssistant: "),
            )
            eos = [self.tokenizer.eos_token_id] if self.tokenizer.eos_token_id is not None else []
            return supervised_sequence(prompt, caption + eos)
        prompt = add_bos(
            self.tokenizer,
            encode_plain(
                self.tokenizer,
                "User: Return the item ID matching this product description.\nDescription:\n",
            )
            + caption
            + encode_plain(self.tokenizer, "\nAssistant: "),
        )
        return supervised_sequence(prompt, sid)


def load_keyword_item_ids(
    keywords_dir: str | Path, domain: str, catalog: SIDCatalog, tokenizer
) -> dict[str, list[int]]:
    path = Path(keywords_dir) / f"{domain}.json"
    with path.open(encoding="utf-8") as handle:
        keywords = json.load(handle)
    if not isinstance(keywords, dict):
        raise ValueError(f"{path} must map ASINs to keyword lists")
    asins = [item["asin"] for item in catalog.domain_items[domain]]
    missing = set(asins) - keywords.keys()
    if missing:
        raise ValueError(f"{path} is missing keywords for {len(missing)} catalog items, including {min(missing)}")
    suffixes = []
    for asin in asins:
        words = keywords[asin]
        if not isinstance(words, list) or len(words) != 5 or any(
            not isinstance(word, str) or not word.strip() for word in words
        ):
            raise ValueError(f"{path}: expected five nonempty keywords for {asin}")
        suffixes.append(" [" + ", ".join(words) + "]")
    encoded = tokenizer(suffixes, add_special_tokens=False)["input_ids"]
    return {asin: catalog.sid_ids(asin) + ids for asin, ids in zip(asins, encoded)}


def recommendation_prompt_ids(
    tokenizer, catalog: SIDCatalog, history: list[str], max_history: int,
    keyword_item_ids: dict[str, list[int]] | None = None,
) -> list[int]:
    history = history[-max_history:]
    instruction = "User: Predict the next product from this chronological purchase history."
    if keyword_item_ids is not None:
        instruction += " Return its item ID followed by its keywords."
    ids = add_bos(tokenizer, encode_plain(tokenizer, instruction + "\nHistory: "))
    item_ids = catalog.sid_ids if keyword_item_ids is None else keyword_item_ids.__getitem__
    separator = encode_plain(tokenizer, ", ")
    for position, asin in enumerate(history):
        if position:
            ids.extend(separator)
        ids.extend(item_ids(asin))
    ids.extend(encode_plain(tokenizer, "\nAssistant: "))
    return ids


class RecommendationDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path,
        domain: str,
        split: str,
        catalog: SIDCatalog,
        tokenizer,
        max_history: int = 20,
        max_examples: int = 0,
        seed: int = 42,
        keyword_item_ids: dict[str, list[int]] | None = None,
    ):
        self.data_dir = Path(data_dir)
        self.domain = domain
        self.split = split
        self.catalog = catalog
        self.tokenizer = tokenizer
        self.max_history = max_history
        self.keyword_item_ids = keyword_item_ids
        self.examples = self._build_examples()
        if max_examples and len(self.examples) > max_examples:
            rng = random.Random(seed)
            self.examples = rng.sample(self.examples, max_examples)

    def _build_examples(self) -> list[tuple[str, list[str], str]]:
        split_dir = self.data_dir / "splits" / self.domain
        train_rows = read_sequence_file(split_dir / "train.txt")
        if self.split == "train":
            examples = []
            for user, items in train_rows:
                for target_index in range(1, len(items)):
                    examples.append((user, items[:target_index], items[target_index]))
            return examples

        target_rows = dict(read_sequence_file(split_dir / f"{self.split}.txt"))
        valid_rows = dict(read_sequence_file(split_dir / "valid.txt"))
        examples = []
        for user, train_items in train_rows:
            history = list(train_items)
            if self.split == "test":
                history.extend(valid_rows[user])
            examples.append((user, history, target_rows[user][0]))
        return examples

    def __len__(self) -> int:
        return len(self.examples)

    def prompt_and_target(self, index: int) -> tuple[list[int], str]:
        _, history, target = self.examples[index]
        return (
            recommendation_prompt_ids(
                self.tokenizer, self.catalog, history, self.max_history, self.keyword_item_ids
            ),
            target,
        )

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        prompt, target = self.prompt_and_target(index)
        if self.keyword_item_ids is None:
            return supervised_sequence(prompt, self.catalog.sid_ids(target))
        target_ids = self.keyword_item_ids[target]
        if self.tokenizer.eos_token_id is not None:
            target_ids = target_ids + [self.tokenizer.eos_token_id]
        return supervised_sequence(prompt, target_ids)


class CausalCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, examples: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_length = max(len(row["input_ids"]) for row in examples)
        input_ids, labels, attention_mask = [], [], []
        for row in examples:
            padding = max_length - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [self.pad_token_id] * padding)
            labels.append(row["labels"] + [-100] * padding)
            attention_mask.append([1] * len(row["input_ids"]) + [0] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def prompt_collate(prompts: list[list[int]], pad_token_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_length = max(map(len, prompts))
    ids, masks, lengths = [], [], []
    for prompt in prompts:
        padding = max_length - len(prompt)
        ids.append(prompt + [pad_token_id] * padding)
        masks.append([1] * len(prompt) + [0] * padding)
        lengths.append(len(prompt))
    return (
        torch.tensor(ids, dtype=torch.long),
        torch.tensor(masks, dtype=torch.long),
        torch.tensor(lengths, dtype=torch.long),
    )
