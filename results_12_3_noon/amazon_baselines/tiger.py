"""Train GenRec's TIGER recommender and rank legal catalog IDs by beam search."""

import json
from functools import partial

import torch
from torch.nn import functional as F
from transformers import Adafactor

from genrec.models import Tiger
from run import BEAM, CODEBOOK, USER_BUCKETS


def catalog_trie(codes, device):
    """Each tensor maps a prefix and a code to the next prefix or final item."""
    layers = [{} for _ in range(len(codes[0]))]
    for item, codes_row in enumerate(codes, start=1):
        for depth, layer in enumerate(layers):
            children = layer.setdefault(tuple(codes_row[:depth]), {})
            children[codes_row[depth]] = item
    tables = []
    for depth, layer in enumerate(layers):
        table = torch.full((len(layer), CODEBOOK), -1, dtype=torch.long)
        terminal = depth == len(layers) - 1
        next_prefix = {} if terminal else {prefix: row for row, prefix in enumerate(layers[depth + 1])}
        for row, (prefix, children) in enumerate(layer.items()):
            for code, item in children.items():
                table[row, code] = item if terminal else next_prefix[(*prefix, code)]
        tables.append(table.to(device))
    return tables


def tiger_inputs(batch, tokens):
    histories = batch.histories
    width = histories.ne(0).sum(dim=1)
    trim = histories.shape[1] - width.max().item()
    history_ids = tokens[histories[:, trim:]].flatten(start_dim=1)
    input_ids = F.pad(history_ids, (1, 0))
    padding_items = histories.shape[1] - trim - width
    user_token = 1 + CODEBOOK * tokens.shape[1] + batch.users
    input_ids.scatter_(1, (padding_items * tokens.shape[1])[:, None], user_token[:, None])
    return input_ids, input_ids.ne(0)


def tiger_loss(model, tokens, batch):
    input_ids, mask = tiger_inputs(batch, tokens)
    loss, logits = model(input_ids, mask, tokens[batch.targets])
    return loss + 1e-4 * logits.float().logsumexp(dim=-1).square().mean()


@torch.inference_mode()
def tiger_rank(model, tokens, trie, batch):
    input_ids, mask = tiger_inputs(batch, tokens)
    network = model.model
    batch_size = len(input_ids)
    device = input_ids.device
    with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
        encoder = network.encoder(input_ids=input_ids, attention_mask=mask)[0]
        previous = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
        nodes = torch.zeros_like(previous)
        scores = torch.zeros(batch_size, 1, device=device)
        cache = None
        for depth, children in enumerate(trie):
            offset = depth * CODEBOOK + 1
            output = network(encoder_outputs=(encoder,), attention_mask=mask, decoder_input_ids=previous,
                             past_key_values=cache, use_cache=True)
            logits = output.logits[:, -1, offset:offset + CODEBOOK].float().view(batch_size, -1, CODEBOOK)
            next_nodes = children[nodes]
            allowed = next_nodes.ge(0)
            log_probs = logits.masked_fill(~allowed, -1e9).log_softmax(dim=-1).masked_fill(~allowed, -torch.inf)
            expanded = (scores[:, :, None] + log_probs).flatten(start_dim=1)
            scores, choices = expanded.topk(BEAM, dim=1)
            selected_nodes = next_nodes.flatten(start_dim=1).gather(1, choices)
            if depth + 1 == len(trie):
                return selected_nodes.masked_fill(~scores.isfinite(), 0)
            width = next_nodes.shape[1]
            batch_offsets = torch.arange(batch_size, device=device)[:, None] * width
            parents = (choices // CODEBOOK + batch_offsets).flatten()
            previous = (choices % CODEBOOK + offset).reshape(-1, 1)
            nodes = selected_nodes.clamp_min(0)
            cache = network._reorder_cache(output.past_key_values, parents)
            if depth == 0:
                encoder = encoder.index_select(0, parents)
                mask = mask.index_select(0, parents)


def prepare(args, items, device):
    index_file = args.tiger_index_dir / f"{args.domain}.json"
    metadata = json.loads(index_file.read_text())
    index = metadata.pop("item_codes")
    if set(index) != set(items):
        raise ValueError(f"TIGER index and evaluation catalog differ for {args.domain}")
    codes = [index[asin] for asin in items]
    width = len(codes[0])
    trie = catalog_trie(codes, device)
    if int(trie[-1].ge(0).sum()) != len(items):
        raise ValueError("TIGER catalog IDs are not unique")
    offsets = torch.arange(width, device=device) * CODEBOOK + 1
    tokens = F.pad(torch.tensor(codes, device=device) + offsets, (0, 0, 1, 0))
    model = Tiger(dict(
        num_layers=4, num_decoder_layers=4, d_model=128, d_ff=1024, num_heads=6,
        d_kv=64, dropout_rate=0.1, feed_forward_proj="relu", sem_id_dim=width,
        vocab_size=width * CODEBOOK + USER_BUCKETS + 1,
    )).to(device)
    # Every matched run has fewer than 10,000 updates, during TIGER's constant-LR phase.
    optimizer = Adafactor(model.parameters(), lr=0.01, eps=(1e-30, 1e-3), clip_threshold=1.0,
                          decay_rate=-0.8, scale_parameter=True, relative_step=False, warmup_init=False)
    return model, optimizer, partial(tiger_loss, model, tokens), partial(tiger_rank, model, tokens, trie), metadata
