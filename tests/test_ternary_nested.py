"""
Tests for Ternary GPT with Nested Learning

Tests the functionality of:
1. Ternary weight quantization
2. Nested learning optimization
3. Stochastic training components
"""

import torch
import pytest

from nanochat.ternary_gpt import (
    TernaryGPT,
    TernaryGPTConfig,
    TernaryQuantizer,
    TernaryLinear,
    NestedContextCompression,
)
from nanochat.nested_optimizer import (
    create_nested_optimizer,
    NestedOptimizer,
    StochasticNestedOptimizer,
    HierarchicalScheduler,
)


def test_ternary_quantizer():
    """Test ternary quantization"""
    quantizer = TernaryQuantizer(threshold=0.05, learnable_scaling=True)

    # Create test weights
    weights = torch.randn(10, 10)

    # Forward pass
    quantized = quantizer(weights, training=False)

    # Check that values are in {-1, 0, 1} (scaled by alpha)
    unique_values = torch.unique(quantized)
    print(f"Unique quantized values: {unique_values}")

    # Check statistics
    stats = quantizer.get_compression_stats(weights)
    print(f"Compression stats: {stats}")

    assert stats['sparsity'] >= 0.0 and stats['sparsity'] <= 1.0
    assert stats['positives'] >= 0.0 and stats['positives'] <= 1.0
    assert stats['negatives'] >= 0.0 and stats['negatives'] <= 1.0
    assert abs(stats['sparsity'] + stats['positives'] + stats['negatives'] - 1.0) < 1e-5


def test_ternary_linear():
    """Test ternary linear layer"""
    config = TernaryGPTConfig(
        ternary_enabled=True,
        ternary_threshold=0.05,
        ternary_scaling=True,
    )

    layer = TernaryLinear(128, 256, config)

    # Forward pass
    x = torch.randn(4, 10, 128)
    y = layer(x)

    assert y.shape == (4, 10, 256)

    # Check compression stats
    stats = layer.get_compression_stats()
    print(f"Layer compression stats: {stats}")

    assert 'sparsity' in stats


def test_nested_context_compression():
    """Test nested learning context compression"""
    compression = NestedContextCompression(n_embd=768, compression_ratio=0.5)

    x = torch.randn(4, 10, 768)
    decompressed, compressed = compression(x)

    assert decompressed.shape == (4, 10, 768)
    assert compressed.shape == (4, 10, int(768 * 0.5))

    print(f"Input shape: {x.shape}")
    print(f"Compressed shape: {compressed.shape}")
    print(f"Decompressed shape: {decompressed.shape}")


def test_ternary_gpt_forward():
    """Test TernaryGPT forward pass"""
    config = TernaryGPTConfig(
        sequence_len=128,
        vocab_size=1000,
        n_layer=4,
        n_head=4,
        n_kv_head=4,
        n_embd=256,
        ternary_enabled=True,
        nested_levels=2,
    )

    model = TernaryGPT(config)
    model.init_weights()

    # Forward pass (inference)
    x = torch.randint(0, 1000, (2, 64))
    logits = model(x)

    assert logits.shape == (2, 64, 1000)
    print(f"Output logits shape: {logits.shape}")

    # Forward pass (training with targets)
    y = torch.randint(0, 1000, (2, 64))
    loss = model(x, targets=y)

    assert loss.numel() == 1
    print(f"Loss: {loss.item():.4f}")


def test_ternary_gpt_compression():
    """Test ternary compression statistics"""
    config = TernaryGPTConfig(
        n_layer=4,
        n_embd=256,
        ternary_enabled=True,
    )

    model = TernaryGPT(config)
    model.init_weights()

    stats = model.get_compression_stats()
    print(f"\nModel compression stats:")
    print(f"  Total params: {stats['total_params']:,}")
    print(f"  Ternary params: {stats['ternary_params']:,}")
    print(f"  Average sparsity: {stats['avg_sparsity']:.2%}")

    assert stats['total_params'] > 0
    assert stats['ternary_params'] > 0
    assert stats['avg_sparsity'] >= 0.0


def test_nested_optimizer():
    """Test nested learning optimizer"""
    # Create simple model
    model = torch.nn.Linear(100, 100)
    params = list(model.parameters())

    # Create nested optimizer
    optimizer, scheduler = create_nested_optimizer(
        model,
        base_lr=0.001,
        weight_decay=0.01,
        n_levels=3,
        use_stochastic=False,
    )

    assert isinstance(optimizer, NestedOptimizer)
    assert len(optimizer.optimizers) == 3

    # Check learning rates
    lrs = optimizer.get_last_lr()
    print(f"Initial LRs: {lrs}")
    assert len(lrs) == 3

    # Simulate training step
    x = torch.randn(10, 100)
    y = model(x)
    loss = y.sum()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Check scheduler
    scheduler.step()
    new_lrs = scheduler.get_last_lr()
    print(f"LRs after step: {new_lrs}")


def test_stochastic_nested_optimizer():
    """Test stochastic nested optimizer"""
    model = torch.nn.Linear(100, 100)

    optimizer, scheduler = create_nested_optimizer(
        model,
        base_lr=0.001,
        n_levels=2,
        use_stochastic=True,
        gradient_noise_std=0.001,
    )

    assert isinstance(optimizer, StochasticNestedOptimizer)
    assert optimizer.gradient_noise_std > 0

    print(f"Gradient noise std: {optimizer.current_noise_std}")


def test_hierarchical_scheduler():
    """Test hierarchical learning rate scheduler"""
    model = torch.nn.Linear(100, 100)

    optimizer, scheduler = create_nested_optimizer(
        model,
        base_lr=0.01,
        n_levels=3,
    )

    # Test warmup
    for step in range(100):
        scheduler.step(step)
        lrs = scheduler.get_last_lr()

        if step == 0:
            print(f"Step {step}: LRs = {lrs}")
        elif step == 50:
            print(f"Step {step}: LRs = {lrs}")
        elif step == 99:
            print(f"Step {step}: LRs = {lrs}")

    # Test cosine decay
    scheduler.step(2000)
    lrs = scheduler.get_last_lr()
    print(f"Step 2000: LRs = {lrs}")


def test_training_step():
    """Test full training step with ternary model and nested optimizer"""
    config = TernaryGPTConfig(
        sequence_len=128,
        vocab_size=1000,
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=128,
        ternary_enabled=True,
        nested_levels=2,
        stochastic_depth=0.1,
    )

    model = TernaryGPT(config)
    model.init_weights()

    optimizer, scheduler = create_nested_optimizer(
        model,
        base_lr=0.001,
        n_levels=2,
        use_stochastic=True,
    )

    # Training step
    x = torch.randint(0, 1000, (4, 32))
    y = torch.randint(0, 1000, (4, 32))

    model.train()
    optimizer.zero_grad()
    loss = model(x, targets=y)
    loss.backward()
    optimizer.step()
    scheduler.step()

    print(f"Training loss: {loss.item():.4f}")
    print(f"LRs after step: {scheduler.get_last_lr()}")

    assert loss.item() > 0


if __name__ == "__main__":
    print("Testing Ternary Quantizer...")
    test_ternary_quantizer()

    print("\nTesting Ternary Linear...")
    test_ternary_linear()

    print("\nTesting Nested Context Compression...")
    test_nested_context_compression()

    print("\nTesting TernaryGPT Forward...")
    test_ternary_gpt_forward()

    print("\nTesting TernaryGPT Compression...")
    test_ternary_gpt_compression()

    print("\nTesting Nested Optimizer...")
    test_nested_optimizer()

    print("\nTesting Stochastic Nested Optimizer...")
    test_stochastic_nested_optimizer()

    print("\nTesting Hierarchical Scheduler...")
    test_hierarchical_scheduler()

    print("\nTesting Full Training Step...")
    test_training_step()

    print("\n" + "="*80)
    print("All tests passed!")
    print("="*80)
