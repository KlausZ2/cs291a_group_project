"""Jointly adapt Gemma's contextual product representation and the tied SID rows."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .catalog import TokenLayout
from .modeling import ItemicCausalLM
from .training import unwrap_model


class JointAlignmentModel(ItemicCausalLM):
    def __init__(self, model_path: str, layout: TokenLayout, code_loss_weight: float, **kwargs):
        super().__init__(model_path, layout.num_itemic_tokens, **kwargs)
        if self.base_vocab_size != layout.base_vocab_size:
            raise ValueError("Catalog and model vocabularies must match")
        self.layout = layout
        self.code_loss_weight = code_loss_weight

    def semantic_code_loss(self, hidden: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        layout = self.layout
        rows, start = torch.where(labels == layout.begin_id)
        # Gemma is causal. The final prompt state can see the description and no target SID.
        text_state = hidden[rows, start - 1].float()
        levels = torch.arange(layout.num_layers, device=labels.device)
        code_ids = labels[rows[:, None], start[:, None] + 1 + levels]
        first_code_id = layout.base_vocab_size + layout.code_offset + levels * layout.codebook_size
        targets = code_ids - first_code_id
        code_rows = self.item_embeddings[layout.code_offset : layout.collision_offset]
        logits = F.linear(text_state, code_rows).reshape(-1, layout.codebook_size)
        # A caption-only batch contributes zero. Each example has the same auxiliary weight
        # across DDP ranks, including batches with different numbers of text->SID examples.
        return F.cross_entropy(logits, targets.flatten(), reduction="sum") / (
            labels.size(0) * layout.num_layers
        )

    def forward(self, input_ids, labels, attention_mask=None):
        hidden = self.hidden_states(input_ids, attention_mask=attention_mask)
        logits, targets = self.supervised_logits(hidden, labels)
        generation_loss = F.cross_entropy(logits, targets)
        if self.code_loss_weight == 0:
            return generation_loss
        return generation_loss + self.code_loss_weight * self.semantic_code_loss(hidden, labels)


@torch.no_grad()
def evaluate_alignment(model, loader, device, max_batches: int = 0) -> dict[str, float]:
    """Report generation CE and full-vocabulary SID exact match on the same held-out items."""
    was_training = model.training
    model.eval()
    network = unwrap_model(model)
    if max_batches and dist.is_initialized():
        max_batches = math.ceil(max_batches / dist.get_world_size())
    totals = torch.zeros(8, dtype=torch.float64, device=device)
    for step, batch in enumerate(loader):
        if max_batches and step >= max_batches:
            break
        batch = {key: value.to(device) for key, value in batch.items()}
        labels = batch["labels"]
        hidden = network.hidden_states(batch["input_ids"], batch["attention_mask"])
        logits, targets = network.supervised_logits(hidden, labels)
        nll = F.cross_entropy(logits, targets, reduction="none")
        sid_tokens = targets >= network.base_vocab_size
        sid_examples = (labels >= network.base_vocab_size).any(dim=1)
        errors = torch.zeros_like(labels[:, 1:], dtype=torch.bool)
        errors[labels[:, 1:] != -100] = logits.argmax(dim=-1) != targets
        exact = sid_examples & ~errors.any(dim=1)
        totals += torch.stack((
            nll.sum(), nll.new_tensor(nll.numel()),
            nll[~sid_tokens].sum(), (~sid_tokens).sum(),
            nll[sid_tokens].sum(), sid_tokens.sum(), exact.sum(), sid_examples.sum(),
        ))
    if dist.is_initialized():
        dist.all_reduce(totals)
    model.train(was_training)
    loss, tokens, text_loss, text_tokens, sid_loss, sid_tokens, exact, items = totals.tolist()
    if not tokens:
        raise ValueError("No validation batches")
    metrics = {"valid_loss": loss / tokens, "validation_sid_examples": int(items)}
    if text_tokens:
        metrics["sid_to_text_nll"] = text_loss / text_tokens
    if items:
        metrics["text_to_sid_nll"] = sid_loss / sid_tokens
        metrics["sid_exact_match"] = exact / items
    return metrics
