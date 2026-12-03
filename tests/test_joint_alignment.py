import pytest
import torch
import torch.nn.functional as F
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

from onerec.alignment import JointAlignmentModel, evaluate_alignment
from onerec.catalog import TokenLayout
from onerec.data import CausalCollator, supervised_sequence
from onerec.modeling import LoRAConfig, build_from_checkpoint


@pytest.fixture
def model(tmp_path):
    layout = TokenLayout(32, 3, 4, 2)
    config = Gemma3TextConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        layer_types=["full_attention"], pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    base = tmp_path / "gemma"
    Gemma3ForCausalLM(config).save_pretrained(base)
    return JointAlignmentModel(
        str(base), layout, 0.1, lora_config=LoRAConfig(rank=2, dropout=0),
        gradient_checkpointing=False,
    )


def test_auxiliary_loss_uses_only_prompt_and_updates_both_sides(model, tmp_path):
    model.eval()
    sid = model.layout.sid_ids([0, 2, 1], 0)
    prompt = [1, 5, 7]
    collate = CausalCollator(0)
    batch = collate([supervised_sequence(prompt, sid)])
    hidden = model.hidden_states(batch["input_ids"], batch["attention_mask"])
    aux = model.semantic_code_loss(hidden, batch["labels"])
    other_inputs = batch["input_ids"].clone()
    other_inputs[:, len(prompt):] = 4
    other_hidden = model.hidden_states(other_inputs, batch["attention_mask"])
    torch.testing.assert_close(aux, model.semantic_code_loss(other_hidden, batch["labels"]))

    aux.backward()
    assert model.item_embeddings.grad[model.layout.code_offset:model.layout.collision_offset].abs().sum() > 0
    assert any(p.grad.abs().sum() > 0 for n, p in model.named_parameters() if n.endswith("lora_B"))
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    torch.optim.SGD(model.parameters(), lr=0.01).step()
    model.save_trainable(tmp_path / "joint")
    loaded = build_from_checkpoint(tmp_path / "joint").eval()
    torch.testing.assert_close(loaded(**batch), model.causal_loss(**batch))

    caption = collate([supervised_sequence([1] + sid, [5, 7])])
    torch.testing.assert_close(model(**caption), model.causal_loss(**caption))


def test_validation_reports_generation_ce_and_whole_sid_matches(model, monkeypatch):
    sid = model.layout.sid_ids([0, 2, 1], 0)
    batch = CausalCollator(0)([
        supervised_sequence([1, 5], sid), supervised_sequence([1, 6], sid),
        supervised_sequence([1] + sid, [3, 8]),
    ])
    targets = batch["labels"][batch["labels"] != -100]
    logits = torch.zeros(len(targets), 32 + model.layout.num_itemic_tokens)
    logits.scatter_(1, targets[:, None], 4.0)
    logits[len(sid) + 1, 0] = 8.0  # One wrong code makes the second SID a miss.
    monkeypatch.setattr(model, "supervised_logits", lambda hidden, labels: (logits, targets))
    metrics = evaluate_alignment(model, [batch], torch.device("cpu"))
    nll = F.cross_entropy(logits, targets, reduction="none")
    assert metrics["sid_exact_match"] == 0.5
    assert metrics["valid_loss"] == pytest.approx(nll.mean().item())
    assert metrics["text_to_sid_nll"] == pytest.approx(nll[targets >= 32].mean().item())
    assert metrics["sid_to_text_nll"] == pytest.approx(nll[targets < 32].mean().item())


def test_full_sft_merges_alignment_and_restores_trained_backbone(model, tmp_path):
    batch = CausalCollator(0)([supervised_sequence([1, 5], model.layout.sid_ids([0, 2, 1], 0))])
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("lora_B"):
                parameter.normal_(std=0.05)

    alignment_path = tmp_path / "alignment"
    model.save_trainable(alignment_path)
    full_model = build_from_checkpoint(alignment_path).eval()
    aligned_loss = full_model(**batch).detach()
    full_model.enable_full_finetuning()
    assert full_model.adapter_count == 0
    assert all(parameter.requires_grad for parameter in full_model.parameters())
    torch.testing.assert_close(full_model(**batch), aligned_loss)

    embedding = full_model.base_model.get_input_embeddings().weight
    initial_embedding = embedding.detach().clone()
    full_model(**batch).backward()
    torch.optim.SGD(full_model.parameters(), lr=0.01).step()
    assert not torch.equal(embedding, initial_embedding)

    output_path = tmp_path / "full_sft"
    full_model.save_trainable(output_path)
    restored = build_from_checkpoint(output_path).eval()
    torch.testing.assert_close(restored.base_model.get_input_embeddings().weight, embedding)
    torch.testing.assert_close(restored(**batch), full_model(**batch))
