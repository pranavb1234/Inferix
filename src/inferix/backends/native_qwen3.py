"""Implements Qwen3 in PyTorch and loads weights from safetensors."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from transformers import DynamicCache

from inferix.backends.metal_attention import MetalPagedDecode


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        work = x.float()
        rms_inv = (work.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt()
        return self.weight * (work * rms_inv).to(x.dtype)


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, cfg, layer: int) -> None:
        super().__init__()
        self.layer = layer
        self.head_dim = cfg.head_dim
        size = cfg.hidden_size
        query = cfg.num_attention_heads * self.head_dim
        kv = cfg.num_key_value_heads * self.head_dim
        self.groups = cfg.num_attention_heads // cfg.num_key_value_heads
        self.q_proj = nn.Linear(size, query, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(size, kv, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(size, kv, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(query, size, bias=cfg.attention_bias)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.sdpa_gqa = tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 5)

    def forward(self, x, cos, sin, mask, cache):
        head_shape = (*x.shape[:2], -1, self.head_dim)
        q = self.q_norm(self.q_proj(x).view(head_shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(head_shape)).transpose(1, 2)
        v = self.v_proj(x).view(head_shape).transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if isinstance(cache, MixedBatchCache):
            attended = cache.attend(self, q, k, v)
        elif isinstance(cache, MetalPagedDecode):
            attended = cache.attend(q, k, v, self.layer)
        else:
            attended = self._dense_attention(q, k, v, mask, cache)
        return self.o_proj(attended.transpose(1, 2).contiguous().flatten(2))

    def _dense_attention(self, q, k, v, mask, cache):
        if cache is not None:
            k, v = cache.update(k, v, self.layer)
        options = {}
        if self.sdpa_gqa and mask is None:
            options["enable_gqa"] = True
        elif self.groups != 1:
            k = self._expand_heads(k)
            v = self._expand_heads(v)
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None and q.shape[-2] > 1,
            scale=self.head_dim ** -0.5, **options,
        )

    def _expand_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, h, t, d = x.shape
        return x.unsqueeze(2).expand(b, h, self.groups, t, d).reshape(b, h * self.groups, t, d)


class MLP(nn.Module):
    def __init__(self, cfg) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg, layer: int) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, layer)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, mask, cache):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


def _build_attention_mask(padding, query_positions, key_count):
    """Build the causal mask in physical cache coordinates, independent of RoPE."""
    if padding is not None and padding.ndim == 4:
        return padding[..., :key_count]
    query_count = len(query_positions)
    if query_count == 1 or query_count == key_count:
        if padding is None or bool(padding[:, :key_count].all()):
            return None
    keys = torch.arange(key_count, device=query_positions.device)
    allowed = (keys <= query_positions[:, None])[None, None]
    if padding is not None:
        allowed = allowed & padding[:, None, None, :key_count].bool()
        if query_count > 1:
            # Fully masked padding queries can produce NaN K/V on Metal.
            # Let these unused queries attend to their own padding position.
            own_position = (keys == query_positions[:, None])[None, None]
            allowed = allowed | (~allowed.any(dim=-1, keepdim=True) & own_position)
    return allowed


class MixedBatchCache:
    """Run attention per request segment while sharing the other model operations."""

    def __init__(
        self, decode_count, decode, decode_mask, prefill, padding, query_positions, end,
    ):
        self.decode_count = decode_count
        self.decode = decode
        self.prefill = prefill
        self.prefill_mask = _build_attention_mask(padding, query_positions, end)
        self.decode_mask = None
        if decode_mask is not None:
            width = decode_mask.shape[-1]
            position = torch.arange(width - 1, width, device=decode_mask.device)
            self.decode_mask = _build_attention_mask(decode_mask, position, width)

    def attend(self, attention, q, k, v):
        count = self.decode_count
        decode_q = q[:, :, :count].transpose(0, 2)
        decode_k = k[:, :, :count].transpose(0, 2)
        decode_v = v[:, :, :count].transpose(0, 2)
        if isinstance(self.decode, MetalPagedDecode):
            decode_output = self.decode.attend(decode_q, decode_k, decode_v, attention.layer)
        else:
            decode_output = attention._dense_attention(
                decode_q, decode_k, decode_v, self.decode_mask, self.decode,
            )
        prefill_output = attention._dense_attention(
            q[:, :, count:], k[:, :, count:], v[:, :, count:], self.prefill_mask, self.prefill,
        )
        return torch.cat((decode_output.transpose(0, 2), prefill_output), dim=2)


class NativeQwen3(nn.Module):
    """Text-only dense Qwen3 with default RoPE and full causal attention."""

    def __init__(self, cfg) -> None:
        super().__init__()
        rope = getattr(cfg, "rope_scaling", None)
        layers = getattr(cfg, "layer_types", None) or []
        if (
            cfg.model_type != "qwen3"
            or cfg.hidden_act != "silu"
            or getattr(cfg, "use_sliding_window", False)
            or any(layer != "full_attention" for layer in layers)
            or (rope and rope.get("rope_type", rope.get("type")) != "default")
            or getattr(cfg, "partial_rotary_factor", 1.0) != 1.0
        ):
            raise ValueError("Native Qwen3 requires full attention, SiLU, and unscaled full RoPE")
        self.config = cfg
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.model.layers = nn.ModuleList(
            DecoderLayer(cfg, index) for index in range(cfg.num_hidden_layers)
        )
        self.model.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.tie_weights()
        exponents = torch.arange(0, cfg.head_dim, 2, device="cpu").float() / cfg.head_dim
        self.register_buffer("inverse_freq", 1.0 / cfg.rope_theta ** exponents, persistent=False)

    @property
    def dtype(self):
        return self.model.embed_tokens.weight.dtype

    def tie_weights(self) -> None:
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=True,
        logits_to_keep: int = 0,
        return_logits: bool = True,
        logit_indices: tuple[int, ...] = (),
    ):
        cache = past_key_values
        if isinstance(cache, MetalPagedDecode) and (
            input_ids.shape[1] != 1 or attention_mask is not None
        ):
            raise ValueError("Direct attention requires one unmasked decode token per request")
        if use_cache and cache is None:
            cache = DynamicCache()
        mixed = isinstance(cache, MixedBatchCache)
        cached = cache.get_seq_length() if cache is not None and not mixed else 0
        end = cached + input_ids.shape[1]
        positions = torch.arange(cached, end, device=input_ids.device)
        rope_positions = positions[None, :] if position_ids is None else position_ids
        freqs = (self.inverse_freq.float()[None, :, None] @ rope_positions[:, None, :].float())
        angles = freqs.transpose(1, 2).repeat(1, 1, 2).unsqueeze(1)
        cos, sin = angles.cos().to(self.dtype), angles.sin().to(self.dtype)
        mask = None if mixed else _build_attention_mask(attention_mask, positions, end)
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x, cos, sin, mask, cache)
        logits = None
        if return_logits:
            states = x[:, logit_indices, :] if logit_indices else x[:, -logits_to_keep:, :]
            logits = self.lm_head(self.model.norm(states))
        return SimpleNamespace(logits=logits, past_key_values=cache)


def load_native_qwen3(model_id: str, device: str, dtype):
    """Load the checkpoint's safetensors directly into the native module."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import GenerationConfig, Qwen3Config

    local = Path(model_id)
    checkpoint = local if local.is_dir() else Path(
        snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])
    )
    config = Qwen3Config.from_pretrained(checkpoint)
    if json.loads((checkpoint / "config.json").read_text())["model_type"] != "qwen3":
        raise ValueError("The native backend requires a dense Qwen3 checkpoint")
    config._commit_hash = checkpoint.name if checkpoint.parent.name == "snapshots" else None
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    with torch.device("meta"):
        model = NativeQwen3(config)
    expected = set(model.state_dict())
    weights = {}
    for shard in shards:
        with safe_open(checkpoint / shard, framework="pt", device="cpu") as file:
            for key in file.keys():
                if key in expected and not (config.tie_word_embeddings and key == "lm_head.weight"):
                    weights[key] = file.get_tensor(key).to(device=device, dtype=dtype)
    if config.tie_word_embeddings and "model.embed_tokens.weight" in weights:
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    model.load_state_dict(weights, strict=True, assign=True)
    model.tie_weights()
    model.to(device=device)
    try:
        model.generation_config = GenerationConfig.from_pretrained(checkpoint)
    except OSError:
        model.generation_config = GenerationConfig.from_model_config(config)
    return model.eval()
