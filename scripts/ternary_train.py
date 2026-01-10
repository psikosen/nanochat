"""
Training script for Ternary GPT with Nested Learning

This script trains a ternary neural network with:
- Ternary weight quantization ({-1, 0, +1})
- Nested learning optimization (multi-level)
- Stochastic training dynamics

Usage:
    torchrun --standalone --nproc_per_node=8 -m scripts.ternary_train -- [options]

    Single GPU:
    python -m scripts.ternary_train -- [options]
"""

import os
import sys
import time
import argparse
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from nanochat.ternary_gpt import TernaryGPT, TernaryGPTConfig
from nanochat.nested_optimizer import create_nested_optimizer
from nanochat.common import get_dist_info, print0
from nanochat.dataloader import DataLoader
from nanochat.checkpoint_manager import CheckpointManager


def parse_args():
    parser = argparse.ArgumentParser(description="Train Ternary GPT with Nested Learning")

    # Model architecture
    parser.add_argument("--depth", type=int, default=12, help="Number of layers")
    parser.add_argument("--width", type=int, default=768, help="Model width (n_embd)")
    parser.add_argument("--n_head", type=int, default=6, help="Number of attention heads")
    parser.add_argument("--n_kv_head", type=int, default=6, help="Number of KV heads")
    parser.add_argument("--sequence_len", type=int, default=1024, help="Sequence length")
    parser.add_argument("--vocab_size", type=int, default=50304, help="Vocabulary size")

    # Ternary quantization
    parser.add_argument("--ternary_threshold", type=float, default=0.05,
                       help="Threshold for ternary quantization")
    parser.add_argument("--no_ternary", action="store_true",
                       help="Disable ternary quantization")
    parser.add_argument("--no_ternary_scaling", action="store_true",
                       help="Disable learned scaling for ternary weights")

    # Nested learning
    parser.add_argument("--nested_levels", type=int, default=3,
                       help="Number of nested optimization levels")
    parser.add_argument("--context_compression_ratio", type=float, default=0.5,
                       help="Context compression ratio for nested learning")

    # Stochastic training
    parser.add_argument("--stochastic_depth", type=float, default=0.1,
                       help="Stochastic depth probability")
    parser.add_argument("--weight_noise_std", type=float, default=0.001,
                       help="Weight noise standard deviation")
    parser.add_argument("--activation_noise_std", type=float, default=0.005,
                       help="Activation noise standard deviation")
    parser.add_argument("--gradient_noise_std", type=float, default=0.001,
                       help="Gradient noise standard deviation")

    # Training
    parser.add_argument("--device_batch_size", type=int, default=32,
                       help="Batch size per device")
    parser.add_argument("--total_batch_size", type=int, default=512,
                       help="Total batch size across all devices")
    parser.add_argument("--sequence_length", type=int, default=1024,
                       help="Training sequence length")
    parser.add_argument("--num_iterations", type=int, default=4800,
                       help="Number of training iterations")

    # Optimization
    parser.add_argument("--lr", type=float, default=0.003,
                       help="Base learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                       help="Weight decay")
    parser.add_argument("--warmup_iters", type=int, default=1000,
                       help="Warmup iterations")

    # Data
    parser.add_argument("--train_data_dir", type=str, default="data/fineweb10B",
                       help="Training data directory")

    # Checkpointing
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/ternary_base",
                       help="Checkpoint directory")
    parser.add_argument("--save_interval", type=int, default=1000,
                       help="Save checkpoint every N iterations")

    # Logging
    parser.add_argument("--log_interval", type=int, default=10,
                       help="Log every N iterations")
    parser.add_argument("--eval_interval", type=int, default=500,
                       help="Evaluate every N iterations")

    return parser.parse_args()


def main():
    args = parse_args()

    # Setup distributed training
    ddp, rank, local_rank, world_size = get_dist_info()
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    torch.cuda.set_device(device)

    print0(f"{'='*80}")
    print0(f"Ternary GPT with Nested Learning - Training")
    print0(f"{'='*80}")
    print0(f"DDP: {ddp}, Rank: {rank}, World Size: {world_size}")
    print0(f"Device: {device}")

    # Create config
    config = TernaryGPTConfig(
        sequence_len=args.sequence_len,
        vocab_size=args.vocab_size,
        n_layer=args.depth,
        n_head=args.n_head,
        n_kv_head=args.n_kv_head,
        n_embd=args.width,
        ternary_enabled=not args.no_ternary,
        ternary_threshold=args.ternary_threshold,
        ternary_scaling=not args.no_ternary_scaling,
        nested_levels=args.nested_levels,
        context_compression_ratio=args.context_compression_ratio,
        stochastic_depth=args.stochastic_depth,
        weight_noise_std=args.weight_noise_std,
        activation_noise_std=args.activation_noise_std,
    )

    print0(f"\nModel Configuration:")
    print0(f"  Layers: {config.n_layer}")
    print0(f"  Width: {config.n_embd}")
    print0(f"  Heads: {config.n_head}")
    print0(f"  Ternary: {config.ternary_enabled}")
    print0(f"  Nested Levels: {config.nested_levels}")
    print0(f"  Stochastic Depth: {config.stochastic_depth}")

    # Create model
    print0(f"\nInitializing model...")
    model = TernaryGPT(config)
    model.init_weights()
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print0(f"Total parameters: {total_params:,}")
    print0(f"Trainable parameters: {trainable_params:,}")

    # Get compression stats
    if config.ternary_enabled:
        stats = model.get_compression_stats()
        print0(f"\nTernary Compression Stats:")
        print0(f"  Average sparsity: {stats['avg_sparsity']:.2%}")
        print0(f"  Ternary params: {stats['ternary_params']:,} / {stats['total_params']:,}")

    # Wrap with DDP if distributed
    if ddp:
        model = DDP(model, device_ids=[local_rank])
        raw_model = model.module
    else:
        raw_model = model

    # Create nested optimizer
    print0(f"\nCreating nested optimizer...")
    optimizer, scheduler = create_nested_optimizer(
        raw_model,
        base_lr=args.lr,
        weight_decay=args.weight_decay,
        n_levels=config.nested_levels,
        use_stochastic=True,
        gradient_noise_std=args.gradient_noise_std,
    )

    print0(f"  Nested levels: {optimizer.config.n_levels}")
    print0(f"  Level LR multipliers: {optimizer.config.level_lr_multipliers}")
    print0(f"  Level update frequencies: {optimizer.config.level_update_frequencies}")

    # Create data loader
    print0(f"\nCreating data loader...")
    train_loader = DataLoader(
        data_dir=args.train_data_dir,
        device=device,
        batch_size=args.device_batch_size,
        sequence_length=args.sequence_length,
        process_rank=rank,
        num_processes=world_size,
    )

    # Calculate gradient accumulation steps
    grad_accum_steps = args.total_batch_size // (args.device_batch_size * world_size)
    print0(f"Gradient accumulation steps: {grad_accum_steps}")

    # Checkpoint manager
    checkpoint_manager = CheckpointManager(args.checkpoint_dir)

    # Training loop
    print0(f"\n{'='*80}")
    print0(f"Starting training for {args.num_iterations} iterations")
    print0(f"{'='*80}\n")

    model.train()
    step = 0
    tokens_seen = 0
    t0 = time.time()

    for step in range(args.num_iterations):
        # Learning rate schedule
        scheduler.step(step)

        # Accumulate gradients
        optimizer.zero_grad()
        loss_accum = 0.0

        for micro_step in range(grad_accum_steps):
            # Get batch
            x, y = train_loader.next_batch()

            # Forward pass
            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                loss = model(x, y)
                loss = loss / grad_accum_steps
                loss_accum += loss.detach()

            # Backward pass
            loss.backward()

        # Optimizer step (nested learning handles multi-level updates)
        optimizer.step()

        # Update tokens seen
        tokens_seen += args.total_batch_size * args.sequence_length

        # Logging
        if step % args.log_interval == 0:
            t1 = time.time()
            dt = t1 - t0
            tokens_per_sec = (args.total_batch_size * args.sequence_length * args.log_interval) / dt
            lrs = scheduler.get_last_lr()

            if ddp:
                dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)

            print0(f"step {step:5d} | loss {loss_accum.item():.4f} | "
                  f"lr {lrs[0]:.2e} | {tokens_per_sec:.0f} tok/s | "
                  f"tokens {tokens_seen:,}")

            # Print nested optimizer info
            if step % (args.log_interval * 10) == 0:
                active_levels = [i for i, flag in enumerate(optimizer.level_update_flags) if flag]
                print0(f"  Active levels: {active_levels} | LRs: {[f'{lr:.2e}' for lr in lrs]}")

            t0 = t1

        # Save checkpoint
        if step > 0 and step % args.save_interval == 0:
            if rank == 0:
                print0(f"\nSaving checkpoint at step {step}...")
                checkpoint_manager.save(
                    raw_model,
                    optimizer,
                    step,
                    loss_accum.item(),
                    checkpoint_name=f"ternary_step_{step}.pt"
                )
                print0(f"Checkpoint saved.\n")

    # Final checkpoint
    if rank == 0:
        print0(f"\nTraining complete! Saving final checkpoint...")
        checkpoint_manager.save(
            raw_model,
            optimizer,
            args.num_iterations,
            loss_accum.item(),
            checkpoint_name="ternary_final.pt"
        )

        # Print final compression stats
        if config.ternary_enabled:
            print0(f"\nFinal Ternary Compression Stats:")
            stats = raw_model.get_compression_stats()
            print0(f"  Average sparsity: {stats['avg_sparsity']:.2%}")
            print0(f"  Memory savings: ~{(1 - 2/32) * 100:.1f}% (2-bit vs 32-bit)")

    print0(f"\n{'='*80}")
    print0(f"Training finished!")
    print0(f"{'='*80}\n")


if __name__ == "__main__":
    main()
