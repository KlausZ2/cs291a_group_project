import pytest
import torch
import torch.nn.functional as F
from transformers import Gemma3ForCausalLM, Gemma3TextConfig

from onerec.modeling import ItemicCausalLM
from .prepare import UNKNOWN, color, contextual, scent
from .train import WeightedSID, pack


def tiny_gemma(tmp_path):
    config = Gemma3TextConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
                              num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                              head_dim=8, sliding_window=4, layer_types=["sliding_attention", "full_attention"])
    Gemma3ForCausalLM(config).save_pretrained(tmp_path)
    net = ItemicCausalLM(str(tmp_path), 16, gradient_checkpointing=False)
    net.enable_full_finetuning()
    return net


@pytest.mark.parametrize("alpha", [0., .1])
def test_packed_loss_and_gradients_match_independent_paths(tmp_path, alpha):
    torch.manual_seed(123)
    net = tiny_gemma(tmp_path)
    inputs = [([2, 4, 6, 8], [64, 66, 67, 68, 69, 65, 5, 3], [
        ([64, 66, 70, 72, 69, 65], .75 * alpha),
        ([64, 76, 77, 78, 69, 65], .25 * alpha)] if alpha else []),
        ([2], [64, 71, 67, 68, 69, 65, 7, 8, 3], [])]
    packed = WeightedSID(net)(*pack(inputs))
    packed.backward()
    grads = [p.grad.clone() for p in net.parameters()]
    net.zero_grad(set_to_none=True)
    ref = torch.tensor(0.)
    for prompt, answer, candidates in inputs:
        for i, (ids, mass) in enumerate([(answer, 1 - sum(w for _, w in candidates)), *candidates]):
            tokens = torch.tensor([prompt + ids[:-1]])
            outputs = net.hidden_states(tokens, torch.ones_like(tokens))[:, len(prompt) - 1:]
            nll = F.cross_entropy(net.output_logits(outputs[0]), torch.tensor(ids), reduction="none")
            ref = ref + mass * nll[:6].sum()
            if i == 0:
                ref = ref + nll[6:].sum()
    ref.backward()
    torch.testing.assert_close(packed, ref, atol=3e-5, rtol=1e-6)
    for actual, param in zip(grads, net.parameters()):
        torch.testing.assert_close(actual, param.grad, atol=3e-5, rtol=3e-4)


def test_recent_preference_and_unknown_scent():
    def item(brand, value):
        return {"brand": brand, "scent": value, "categories": [["Beauty", "Hair", "Shampoos"]]}
    attrs = {"A": item("x", "unscented"), "B": item("y", "unscented"),
             "C": item("x", "citrus"), "D": item("z", "unscented"), "E": item("x", UNKNOWN)}
    opts = [("B", 1.), ("C", 1.)]
    assert contextual(["B", "D"], "A", attrs, opts) == ([("B", .75), ("C", .25)], ["scent"])
    assert contextual(["C", "E"], "A", attrs, opts) == ([("B", .25), ("C", .75)], ["brand"])
    assert contextual(["B"], "A", attrs, opts) == ([("B", .5), ("C", .5)], [])
    assert scent("lavender extract shampoo", "")[0] == UNKNOWN
    assert scent("shampoo", "fragrance-free")[0] == "unscented"
    assert scent("lavender scented", "citrus scented")[0] == "lavender"


def test_color_requires_an_explicit_variant():
    assert color("Black Beauty Board Game", "")[0] == UNKNOWN
    assert color("Protective helmet (Blue)", "") == ("blue", "title")
    assert color("Helmet", "Color: grey") == ("gray", "description")
    assert color("Helmet", "Color: red/blue")[0] == UNKNOWN
