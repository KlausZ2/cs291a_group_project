from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModelForCausalLM


@dataclass
class LoRAConfig:
    rank: int = 0
    alpha: float = 16.0
    dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    @classmethod
    def from_dict(cls, value: dict | None) -> "LoRAConfig":
        if not value:
            return cls()
        value = dict(value)
        if "target_modules" in value:
            value["target_modules"] = tuple(value["target_modules"])
        return cls(**value)


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, config: LoRAConfig):
        super().__init__()
        self.base_layer = base_layer
        self.rank = config.rank
        self.scaling = config.alpha / config.rank
        self.dropout = nn.Dropout(config.dropout)
        # FP32 adapters make small-model LoRA stable even when the backbone is BF16.
        self.lora_A = nn.Parameter(torch.empty(config.rank, base_layer.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base_layer.out_features, config.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        result = self.base_layer(inputs)
        update = F.linear(F.linear(self.dropout(inputs).float(), self.lora_A), self.lora_B)
        return result + (update * self.scaling).to(result.dtype)


def inject_lora(module: nn.Module, config: LoRAConfig) -> int:
    """Replace selected Linear children in place and return the adapter count."""
    if config.rank <= 0:
        return 0
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in config.target_modules:
            setattr(module, name, LoRALinear(child, config))
            count += 1
        else:
            count += inject_lora(child, config)
    return count


class ItemicCausalLM(nn.Module):
    """Gemma with a virtual vocabulary of tied trainable itemic rows."""

    def __init__(
        self,
        model_name_or_path: str,
        num_itemic_tokens: int,
        lora_config: LoRAConfig | None = None,
        dtype: str = "auto",
        seed: int = 42,
        gradient_checkpointing: bool = True,
    ):
        super().__init__()
        self.model_name_or_path = model_name_or_path
        self.lora_config = lora_config or LoRAConfig()
        self.save_full_backbone = False
        load_dtype = dtype
        if dtype != "auto":
            load_dtype = getattr(torch, dtype)
        self.base_model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path, dtype=load_dtype, low_cpu_mem_usage=True
        )
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)
        self.base_vocab_size = self.base_model.get_input_embeddings().num_embeddings
        self.hidden_size = self.base_model.config.hidden_size
        self.num_itemic_tokens = int(num_itemic_tokens)

        generator = torch.Generator(device="cpu").manual_seed(seed)
        base_weight = self.base_model.get_input_embeddings().weight.detach().cpu()
        sampled_rows = torch.randint(
            0, self.base_vocab_size, (self.num_itemic_tokens,), generator=generator
        )
        # Sampling empirical rows preserves the joint mean/covariance structure.
        initial = base_weight[sampled_rows].float().clone()
        initial.add_(torch.randn(initial.shape, generator=generator) * 1e-4)
        self.item_embeddings = nn.Parameter(initial)

        adapter_count = inject_lora(self.base_model.model, self.lora_config)
        if self.lora_config.rank > 0 and adapter_count == 0:
            raise RuntimeError("LoRA was requested but no target Linear modules were found")
        self.adapter_count = adapter_count
        if gradient_checkpointing:
            self.base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        self.base_model.config.use_cache = False

    @property
    def device(self) -> torch.device:
        return self.item_embeddings.device

    @property
    def backbone_dtype(self) -> torch.dtype:
        return self.base_model.get_input_embeddings().weight.dtype

    def input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        is_item = input_ids >= self.base_vocab_size
        if torch.any(input_ids < 0) or torch.any(input_ids >= self.base_vocab_size + self.num_itemic_tokens):
            raise IndexError("input_ids contain values outside the base + itemic vocabulary")
        safe_base_ids = input_ids.masked_fill(is_item, 0)
        embeddings = self.base_model.get_input_embeddings()(safe_base_ids)
        if is_item.any():
            item_indices = (input_ids - self.base_vocab_size).clamp_min(0)
            item_values = F.embedding(item_indices, self.item_embeddings)
            embed_scale = getattr(self.base_model.get_input_embeddings(), "embed_scale", 1.0)
            item_values = item_values * embed_scale
            embeddings = torch.where(is_item.unsqueeze(-1), item_values.to(embeddings.dtype), embeddings)
        return embeddings

    def hidden_states(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        outputs = self.base_model.model(
            inputs_embeds=self.input_embeddings(input_ids),
            attention_mask=attention_mask,
            use_cache=False,
            return_dict=True,
        )
        return outputs.last_hidden_state

    def cached_hidden_states(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        past_key_values=None,
        position_ids: torch.Tensor | None = None,
    ):
        """Inference-only hidden states with a mutable Transformers KV cache."""
        outputs = self.base_model.model(
            inputs_embeds=self.input_embeddings(input_ids),
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
            use_cache=True,
            return_dict=True,
        )
        return outputs.last_hidden_state, outputs.past_key_values

    def output_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        base_weight = self.base_model.get_output_embeddings().weight
        base_logits = F.linear(hidden, base_weight)
        item_logits = F.linear(hidden, self.item_embeddings.to(hidden.dtype))
        return torch.cat((base_logits, item_logits), dim=-1)

    def item_logits(self, hidden: torch.Tensor, indices: torch.Tensor | None = None) -> torch.Tensor:
        weight = self.item_embeddings if indices is None else self.item_embeddings[indices]
        return F.linear(hidden, weight.to(hidden.dtype))

    def causal_loss(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden = self.hidden_states(input_ids, attention_mask=attention_mask)
        logits, targets = self.supervised_logits(hidden, labels)
        return F.cross_entropy(logits, targets)

    def supervised_logits(
        self, hidden: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shifted_labels = labels[:, 1:].contiguous()
        selected = shifted_labels.ne(-100)
        if not selected.any():
            raise ValueError("Batch contains no supervised target tokens")
        return self.output_logits(hidden[:, :-1][selected]).float(), shifted_labels[selected]

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """DDP-compatible training entry point returning the scalar LM loss."""
        return self.causal_loss(input_ids, labels, attention_mask)

    def trainable_parameter_summary(self) -> dict:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        return {
            "trainable": trainable,
            "total_loaded": total,
            "fraction": trainable / total,
            "lora_layers": self.adapter_count,
        }

    @torch.no_grad()
    def enable_full_finetuning(self) -> None:
        # Preserve the alignment function when the input checkpoint has LoRA.
        for parent in self.base_model.modules():
            for name, layer in parent.named_children():
                if isinstance(layer, LoRALinear):
                    linear = layer.base_layer
                    update = (layer.lora_B.float() @ layer.lora_A.float()) * layer.scaling
                    linear.weight.add_(update.to(linear.weight.dtype))
                    setattr(parent, name, linear)
        self.lora_config = LoRAConfig()
        self.adapter_count = 0
        self.save_full_backbone = True
        self.requires_grad_(True)

    def save_trainable(self, output_dir: str | Path, metadata: dict | None = None) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        tensors = {"item_embeddings": self.item_embeddings.detach().cpu().contiguous()}
        for name, parameter in self.named_parameters():
            if ".lora_A" in name or ".lora_B" in name:
                tensors[name] = parameter.detach().cpu().contiguous()
        save_file(tensors, output_dir / "trainable.safetensors")
        config = {
            "base_model": self.model_name_or_path,
            "base_vocab_size": self.base_vocab_size,
            "num_itemic_tokens": self.num_itemic_tokens,
            "tied_item_embeddings": True,
            "lora": asdict(self.lora_config),
        }
        if metadata:
            config.update(metadata)
        if self.save_full_backbone:
            backbone_dir = "backbone"
            self.base_model.save_pretrained(output_dir / backbone_dir)
            config["backbone_dir"] = backbone_dir
        with open(output_dir / "adapter_config.json", "w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, ensure_ascii=False)

    def load_trainable(self, checkpoint_dir: str | Path) -> None:
        checkpoint_dir = Path(checkpoint_dir)
        tensors = load_file(checkpoint_dir / "trainable.safetensors", device="cpu")
        expected = tuple(self.item_embeddings.shape)
        if tuple(tensors["item_embeddings"].shape) != expected:
            raise ValueError(
                f"Item embedding shape mismatch: checkpoint={tuple(tensors['item_embeddings'].shape)}, "
                f"model={expected}"
            )
        state = {key: value for key, value in tensors.items() if key != "item_embeddings"}
        self.item_embeddings.data.copy_(tensors["item_embeddings"].to(self.item_embeddings.device))
        if state:
            incompatible = self.load_state_dict(state, strict=False)
            unexpected = [key for key in incompatible.unexpected_keys if "lora_" in key]
            if unexpected:
                raise RuntimeError(f"Unexpected LoRA keys: {unexpected}")


def read_adapter_config(checkpoint_dir: str | Path) -> dict:
    with open(Path(checkpoint_dir) / "adapter_config.json", encoding="utf-8") as handle:
        return json.load(handle)


def build_from_checkpoint(
    checkpoint_dir: str | Path,
    device: str | torch.device = "cpu",
    dtype: str = "auto",
    gradient_checkpointing: bool = False,
) -> ItemicCausalLM:
    config = read_adapter_config(checkpoint_dir)
    backbone = config["base_model"]
    if "backbone_dir" in config:
        backbone = str(Path(checkpoint_dir) / config["backbone_dir"])
    model = ItemicCausalLM(
        backbone,
        config["num_itemic_tokens"],
        lora_config=LoRAConfig.from_dict(config.get("lora")),
        dtype=dtype,
        gradient_checkpointing=gradient_checkpointing,
    )
    model.model_name_or_path = config["base_model"]
    model.save_full_backbone = "backbone_dir" in config
    model.load_trainable(checkpoint_dir)
    return model.to(device)
