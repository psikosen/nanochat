"""
Ternary GPT with Nested Learning and Stochastic Training

This module implements a ternary neural network variant of the GPT architecture
that incorporates:
1. Ternary weight quantization ({-1, 0, +1}) for memory efficiency
2. Nested learning inspired by HOPE architecture (NeurIPS 2025)
3. Stochastic training with controlled noise injection

References:
- Ternary Neural Networks: https://www.nature.com/articles/s42005-025-01972-y
- Nested Learning: https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/
- Stochastic Optimization: https://www.esann.org/sites/default/files/proceedings/2025/ES2025-182.pdf
"""

import math
from functools import partial
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import get_dist_info, print0
from nanochat.gpt import norm, apply_rotary_emb, repeat_kv


@dataclass
class TernaryGPTConfig:
    """Configuration for Ternary GPT with Nested Learning"""
    sequence_len: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768

    # Ternary quantization parameters
    ternary_enabled: bool = True
    ternary_threshold: float = 0.05  # Threshold for zero quantization
    ternary_scaling: bool = True  # Learned scaling factors

    # Nested learning parameters
    nested_levels: int = 3  # Number of nested optimization levels
    context_compression_ratio: float = 0.5  # Compression ratio between levels

    # Stochastic training parameters
    stochastic_depth: float = 0.1  # Stochastic depth probability
    weight_noise_std: float = 0.01  # Standard deviation for weight noise
    activation_noise_std: float = 0.005  # Standard deviation for activation noise


class TernaryQuantizer(nn.Module):
    """
    Ternary weight quantization with learned thresholds and scaling.
    Quantizes weights to {-1, 0, +1} during forward pass while maintaining
    full-precision weights for gradient updates.
    """
    def __init__(self, threshold: float = 0.05, learnable_scaling: bool = True):
        super().__init__()
        self.threshold = threshold
        if learnable_scaling:
            self.alpha = nn.Parameter(torch.ones(1))
        else:
            self.register_buffer('alpha', torch.ones(1))

    def forward(self, weight: torch.Tensor, training: bool = True) -> torch.Tensor:
        """
        Quantize weights to ternary values.

        Args:
            weight: Full-precision weights
            training: Whether in training mode

        Returns:
            Quantized ternary weights
        """
        if not training and not self.training:
            # During inference, use hard quantization
            return self._hard_quantize(weight)

        # During training, use straight-through estimator
        # Forward: quantized weights, Backward: gradients flow to full-precision weights
        quantized = self._hard_quantize(weight)

        # Straight-through estimator: copy gradients
        return weight + (quantized - weight).detach()

    def _hard_quantize(self, weight: torch.Tensor) -> torch.Tensor:
        """Hard ternary quantization: {-1, 0, +1}"""
        # Calculate dynamic threshold based on weight statistics
        threshold = self.threshold * weight.abs().mean()

        # Quantize to {-1, 0, +1}
        mask = weight.abs() > threshold
        quantized = torch.sign(weight) * mask.float()

        # Apply learned scaling factor
        return self.alpha * quantized

    def get_compression_stats(self, weight: torch.Tensor) -> dict:
        """Get statistics about weight compression"""
        quantized = self._hard_quantize(weight)
        total = weight.numel()
        zeros = (quantized == 0).sum().item()
        positives = (quantized > 0).sum().item()
        negatives = (quantized < 0).sum().item()

        return {
            'sparsity': zeros / total,
            'positives': positives / total,
            'negatives': negatives / total,
            'scale': self.alpha.item() if isinstance(self.alpha, nn.Parameter) else 1.0
        }


class TernaryLinear(nn.Module):
    """Linear layer with ternary weights"""
    def __init__(self, in_features: int, out_features: int,
                 ternary_config: TernaryGPTConfig, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Full-precision weights for training
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)

        # Ternary quantizer
        if ternary_config.ternary_enabled:
            self.quantizer = TernaryQuantizer(
                threshold=ternary_config.ternary_threshold,
                learnable_scaling=ternary_config.ternary_scaling
            )
        else:
            self.quantizer = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.quantizer is not None:
            weight = self.quantizer(self.weight, training=self.training)
        else:
            weight = self.weight

        return F.linear(x, weight, self.bias)

    def get_compression_stats(self) -> dict:
        """Get ternary compression statistics"""
        if self.quantizer is not None:
            return self.quantizer.get_compression_stats(self.weight)
        return {}


class StochasticActivation(nn.Module):
    """
    Adds controlled stochastic noise to activations during training.
    Inspired by Neural SDEs and stochastic training methods.
    """
    def __init__(self, noise_std: float = 0.005):
        super().__init__()
        self.noise_std = noise_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.noise_std > 0:
            noise = torch.randn_like(x) * self.noise_std
            return x + noise
        return x


class NestedContextCompression(nn.Module):
    """
    Implements nested learning's context compression mechanism.
    Compresses internal representations across multiple levels.
    """
    def __init__(self, n_embd: int, compression_ratio: float = 0.5):
        super().__init__()
        self.n_embd = n_embd
        self.compressed_dim = max(int(n_embd * compression_ratio), 64)

        # Compression and decompression layers
        self.compress = nn.Linear(n_embd, self.compressed_dim, bias=False)
        self.decompress = nn.Linear(self.compressed_dim, n_embd, bias=False)

        # Learned gating for residual connection
        self.gate = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compress and decompress with residual connection.

        Returns:
            decompressed: Reconstructed representation
            compressed: Compressed context for next level
        """
        compressed = self.compress(x)
        decompressed = self.decompress(compressed)

        # Gated residual connection
        output = self.gate * decompressed + (1 - self.gate) * x

        return output, compressed


class TernaryCausalSelfAttention(nn.Module):
    """Causal self-attention with ternary weights"""
    def __init__(self, config: TernaryGPTConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head

        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0

        # Ternary linear layers
        self.c_q = TernaryLinear(self.n_embd, self.n_head * self.head_dim, config)
        self.c_k = TernaryLinear(self.n_embd, self.n_kv_head * self.head_dim, config)
        self.c_v = TernaryLinear(self.n_embd, self.n_kv_head * self.head_dim, config)
        self.c_proj = TernaryLinear(self.n_embd, self.n_embd, config)

        # Stochastic activation
        self.stochastic = StochasticActivation(config.activation_noise_std)

    def forward(self, x, cos_sin, kv_cache=None):
        B, T, C = x.size()

        # Project with ternary weights
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        # Apply rotary embeddings and normalization
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # KV cache handling (same as original)
        if kv_cache is not None:
            k, v = kv_cache.insert_kv(self.layer_idx, k, v)
        Tq = q.size(2)
        Tk = k.size(2)

        # MQA: replicate key/value heads
        nrep = self.n_head // self.n_kv_head
        k, v = repeat_kv(k, nrep), repeat_kv(v, nrep)

        # Attention computation
        if kv_cache is None or Tq == Tk:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif Tq == 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            attn_mask = torch.zeros((Tq, Tk), dtype=torch.bool, device=q.device)
            prefix_len = Tk - Tq
            if prefix_len > 0:
                attn_mask[:, :prefix_len] = True
            attn_mask[:, prefix_len:] = torch.tril(torch.ones((Tq, Tq), dtype=torch.bool, device=q.device))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)

        # Reassemble and project
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        y = self.c_proj(y)

        # Add stochastic noise during training
        y = self.stochastic(y)

        return y


class TernaryMLP(nn.Module):
    """MLP with ternary weights and stochastic activations"""
    def __init__(self, config: TernaryGPTConfig):
        super().__init__()
        self.c_fc = TernaryLinear(config.n_embd, 4 * config.n_embd, config)
        self.c_proj = TernaryLinear(4 * config.n_embd, config.n_embd, config)
        self.stochastic = StochasticActivation(config.activation_noise_std)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.stochastic(x)  # Stochastic noise after activation
        x = self.c_proj(x)
        return x


class TernaryBlock(nn.Module):
    """Transformer block with ternary weights and nested learning"""
    def __init__(self, config: TernaryGPTConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn = TernaryCausalSelfAttention(config, layer_idx)
        self.mlp = TernaryMLP(config)

        # Nested context compression (applied every few layers)
        if config.nested_levels > 1 and layer_idx % (config.n_layer // config.nested_levels) == 0:
            self.context_compression = NestedContextCompression(
                config.n_embd, config.context_compression_ratio
            )
        else:
            self.context_compression = None

        # Stochastic depth
        self.stochastic_depth_prob = config.stochastic_depth

    def forward(self, x, cos_sin, kv_cache=None):
        # Standard transformer block with pre-norm
        attn_out = self.attn(norm(x), cos_sin, kv_cache)

        # Stochastic depth for attention
        if self.training and torch.rand(1).item() < self.stochastic_depth_prob:
            attn_out = attn_out * 0.0

        x = x + attn_out

        mlp_out = self.mlp(norm(x))

        # Stochastic depth for MLP
        if self.training and torch.rand(1).item() < self.stochastic_depth_prob:
            mlp_out = mlp_out * 0.0

        x = x + mlp_out

        # Apply context compression at certain layers (nested learning)
        if self.context_compression is not None:
            x, compressed_context = self.context_compression(x)
            # compressed_context can be used for auxiliary losses or multi-level optimization

        return x


class TernaryGPT(nn.Module):
    """
    Ternary GPT with Nested Learning and Stochastic Training

    Combines:
    - Ternary weight quantization for efficiency
    - Nested learning for multi-level optimization
    - Stochastic training for robustness
    """
    def __init__(self, config: TernaryGPTConfig):
        super().__init__()
        self.config = config

        # Embeddings (keep full precision for now)
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
            "h": nn.ModuleList([TernaryBlock(config, i) for i in range(config.n_layer)]),
        })

        # Output head (can be ternary too)
        if config.ternary_enabled:
            self.lm_head = TernaryLinear(config.n_embd, config.vocab_size, config)
        else:
            self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Rotary embeddings
        self.rotary_seq_len = config.sequence_len * 10
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        # Cast embeddings to bfloat16
        self.transformer.wte.to(dtype=torch.bfloat16)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
        """Same as original GPT"""
        if device is None:
            device = torch.device('cpu')
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.bfloat16(), sin.bfloat16()
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]
        return cos, sin

    def init_weights(self):
        """Initialize weights"""
        self.apply(self._init_weights)

        # Zero out output projections
        if isinstance(self.lm_head, TernaryLinear):
            torch.nn.init.zeros_(self.lm_head.weight)
        else:
            torch.nn.init.zeros_(self.lm_head.weight)

        for block in self.transformer.h:
            torch.nn.init.zeros_(block.mlp.c_proj.weight)
            torch.nn.init.zeros_(block.attn.c_proj.weight)

        # Reinit rotary embeddings on proper device
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(
            self.rotary_seq_len, head_dim, device=self.transformer.wte.weight.device
        )
        self.cos, self.sin = cos, sin

    def _init_weights(self, module):
        """Initialize module weights"""
        if isinstance(module, (nn.Linear, TernaryLinear)):
            if isinstance(module, TernaryLinear):
                weight = module.weight
            else:
                weight = module.weight

            fan_out = weight.size(0)
            fan_in = weight.size(1)
            std = 1.0 / math.sqrt(fan_in) * min(1.0, math.sqrt(fan_out / fan_in))
            torch.nn.init.normal_(weight, mean=0.0, std=std)

            if hasattr(module, 'bias') and module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=1.0)

    def get_device(self):
        return self.transformer.wte.weight.device

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean'):
        """Forward pass"""
        B, T = idx.size()

        # Get rotary embeddings
        assert T <= self.cos.size(1), f"Sequence length {T} exceeds rotary cache {self.cos.size(1)}"
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T]

        # Forward through transformer
        x = self.transformer.wte(idx)
        x = norm(x)

        for block in self.transformer.h:
            x = block(x, cos_sin, kv_cache)

        x = norm(x)

        # Compute logits
        softcap = 15
        if targets is not None:
            logits = self.lm_head(x)
            logits = softcap * torch.tanh(logits / softcap)
            logits = logits.float()
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
                reduction=loss_reduction
            )
            return loss
        else:
            logits = self.lm_head(x)
            logits = softcap * torch.tanh(logits / softcap)
            return logits

    def get_compression_stats(self) -> dict:
        """Get ternary compression statistics across all layers"""
        stats = {
            'layer_stats': [],
            'total_params': 0,
            'ternary_params': 0,
            'avg_sparsity': 0.0
        }

        total_sparsity = 0
        n_ternary_layers = 0

        for name, module in self.named_modules():
            if isinstance(module, TernaryLinear):
                layer_stats = module.get_compression_stats()
                if layer_stats:
                    stats['layer_stats'].append({
                        'name': name,
                        **layer_stats
                    })
                    total_sparsity += layer_stats['sparsity']
                    n_ternary_layers += 1
                    stats['ternary_params'] += module.weight.numel()

            if hasattr(module, 'weight') and isinstance(module.weight, nn.Parameter):
                stats['total_params'] += module.weight.numel()

        if n_ternary_layers > 0:
            stats['avg_sparsity'] = total_sparsity / n_ternary_layers

        return stats

    def estimate_flops(self):
        """Estimate FLOPs (reduced due to ternary weights)"""
        # Standard FLOP count
        nparams = sum(p.numel() for p in self.parameters())
        nparams_embedding = self.transformer.wte.weight.numel()
        l, h, q, t = self.config.n_layer, self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        num_flops_per_token = 6 * (nparams - nparams_embedding) + 12 * l * h * q * t

        # Reduce by estimated sparsity (ternary weights are ~50% sparse typically)
        if self.config.ternary_enabled:
            num_flops_per_token *= 0.5  # Rough estimate

        return num_flops_per_token

    @torch.inference_mode()
    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
        """Generate tokens (same as original GPT)"""
        assert isinstance(tokens, list)
        device = self.get_device()
        rng = None
        if temperature > 0:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)

        ids = torch.tensor([tokens], dtype=torch.long, device=device)
        for _ in range(max_tokens):
            logits = self.forward(ids)
            logits = logits[:, -1, :]

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')

            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
            else:
                next_ids = torch.argmax(logits, dim=-1, keepdim=True)

            ids = torch.cat((ids, next_ids), dim=1)
            token = next_ids.item()
            yield token
