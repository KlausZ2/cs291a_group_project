import json

from onerec.catalog import SIDCatalog, TokenLayout
from onerec.data import CausalCollator
from onerec.training import gradient_accumulation_steps


def test_layout_and_catalog_ids_are_unique(tmp_path):
    layout = TokenLayout(
        base_vocab_size=100, num_layers=3, codebook_size=4, max_collision=2
    )
    payload = {
        "layout": layout.to_dict(),
        "items": [
            {"asin": "a", "domains": ["Beauty"], "codes": [1, 2, 3], "collision": 0},
            {"asin": "b", "domains": ["Beauty"], "codes": [1, 2, 3], "collision": 1},
        ],
    }
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    catalog = SIDCatalog.load(path)
    assert catalog.sid_ids("a") != catalog.sid_ids("b")
    assert len(catalog.sid_ids("a")) == 6
    valid, final = catalog.domain_trie("Beauty")
    assert valid[(1, 2, 3)] == {0, 1}
    assert final[(1, 2, 3, 1)] == "b"


def test_causal_collator_masks_padding():
    collator = CausalCollator(pad_token_id=0)
    batch = collator(
        [
            {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
            {"input_ids": [1, 4], "labels": [-100, 4]},
        ]
    )
    assert batch["input_ids"].tolist() == [[1, 2, 3], [1, 4, 0]]
    assert batch["labels"].tolist() == [[-100, 2, 3], [-100, 4, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]


def test_global_batch_is_stable_across_world_sizes():
    assert gradient_accumulation_steps(0, 16, 1, 1) == 16
    assert gradient_accumulation_steps(0, 16, 1, 2) == 8
    assert gradient_accumulation_steps(0, 32, 4, 4) == 2
