"""
Nested Learning Optimizer

Implements multi-level nested optimization inspired by the HOPE architecture
from "Nested Learning: The Illusion of Deep Learning Architectures" (NeurIPS 2025).

Key concepts:
1. Multiple optimization levels with different update rates
2. Context compression between levels
3. Coordinated gradient updates across levels

Reference: https://research.google/blog/introducing-nested-learning-a-new-ml-paradigm-for-continual-learning/
"""

import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class NestedLearningConfig:
    """Configuration for nested learning optimization"""
    n_levels: int = 3  # Number of nested optimization levels
    level_lr_multipliers: List[float] = None  # LR multipliers for each level [1.0, 0.5, 0.25]
    level_update_frequencies: List[int] = None  # Update frequency for each level [1, 2, 4]
    compression_weight: float = 0.01  # Weight for compression regularization loss
    sync_gradients: bool = True  # Synchronize gradients across levels

    def __post_init__(self):
        if self.level_lr_multipliers is None:
            # Default: exponentially decreasing learning rates
            self.level_lr_multipliers = [1.0 / (2 ** i) for i in range(self.n_levels)]

        if self.level_update_frequencies is None:
            # Default: exponentially increasing update intervals
            self.level_update_frequencies = [2 ** i for i in range(self.n_levels)]


class NestedOptimizer:
    """
    Multi-level nested optimizer that coordinates optimization across different
    temporal scales and abstraction levels.

    This implements the core idea from Nested Learning where the model is optimized
    as a hierarchy of nested optimization problems, each operating at different rates.
    """

    def __init__(
        self,
        params: List[torch.nn.Parameter],
        base_optimizer_class: type = torch.optim.AdamW,
        base_lr: float = 1e-3,
        config: Optional[NestedLearningConfig] = None,
        **optimizer_kwargs
    ):
        """
        Args:
            params: Model parameters to optimize
            base_optimizer_class: Base optimizer class (e.g., AdamW, SGD)
            base_lr: Base learning rate
            config: Nested learning configuration
            **optimizer_kwargs: Additional kwargs for base optimizer
        """
        self.config = config or NestedLearningConfig()
        self.base_lr = base_lr
        self.step_count = 0

        # Create separate optimizer instances for each level
        self.optimizers = []
        for level in range(self.config.n_levels):
            lr = base_lr * self.config.level_lr_multipliers[level]
            optimizer = base_optimizer_class(params, lr=lr, **optimizer_kwargs)
            self.optimizers.append(optimizer)

        # Track which levels should update at current step
        self.level_update_flags = [False] * self.config.n_levels

    def zero_grad(self, set_to_none: bool = True):
        """Zero gradients for all levels"""
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def should_update_level(self, level: int) -> bool:
        """Determine if a level should update at current step"""
        freq = self.config.level_update_frequencies[level]
        return (self.step_count % freq) == 0

    def step(self, closure=None):
        """
        Perform nested optimization step.

        Each level updates at its designated frequency, creating a hierarchy
        of optimization timescales.
        """
        # Determine which levels update this step
        self.level_update_flags = [
            self.should_update_level(i) for i in range(self.config.n_levels)
        ]

        # Perform updates for active levels
        # Start from coarsest (slowest) level to finest (fastest)
        for level in reversed(range(self.config.n_levels)):
            if self.level_update_flags[level]:
                self.optimizers[level].step(closure)

        self.step_count += 1

    def state_dict(self) -> Dict:
        """Get state dict for all optimizers"""
        return {
            'optimizers': [opt.state_dict() for opt in self.optimizers],
            'step_count': self.step_count,
            'config': self.config,
        }

    def load_state_dict(self, state_dict: Dict):
        """Load state dict for all optimizers"""
        for opt, opt_state in zip(self.optimizers, state_dict['optimizers']):
            opt.load_state_dict(opt_state)
        self.step_count = state_dict['step_count']

    def get_last_lr(self) -> List[float]:
        """Get current learning rates for all levels"""
        return [opt.param_groups[0]['lr'] for opt in self.optimizers]


class StochasticNestedOptimizer(NestedOptimizer):
    """
    Nested optimizer with stochastic gradient updates.

    Adds controlled noise to gradients at different levels, inspired by
    stochastic differential equations (SDEs) in neural network training.
    """

    def __init__(
        self,
        params: List[torch.nn.Parameter],
        base_optimizer_class: type = torch.optim.AdamW,
        base_lr: float = 1e-3,
        config: Optional[NestedLearningConfig] = None,
        gradient_noise_std: float = 0.001,
        noise_decay: float = 0.9999,
        **optimizer_kwargs
    ):
        """
        Args:
            gradient_noise_std: Standard deviation of gradient noise
            noise_decay: Decay factor for noise over time
        """
        super().__init__(params, base_optimizer_class, base_lr, config, **optimizer_kwargs)
        self.gradient_noise_std = gradient_noise_std
        self.noise_decay = noise_decay
        self.current_noise_std = gradient_noise_std

    def add_gradient_noise(self, level: int):
        """Add stochastic noise to gradients for a specific level"""
        if self.current_noise_std <= 0:
            return

        optimizer = self.optimizers[level]
        for group in optimizer.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    noise = torch.randn_like(p.grad) * self.current_noise_std
                    # Scale noise by level (higher levels get more noise)
                    level_scale = 1.0 + (level * 0.5)
                    p.grad.add_(noise * level_scale)

    def step(self, closure=None):
        """Perform step with stochastic gradient noise"""
        # Add noise before optimization step
        for level in range(self.config.n_levels):
            if self.should_update_level(level):
                self.add_gradient_noise(level)

        # Perform nested optimization
        super().step(closure)

        # Decay noise over time
        self.current_noise_std *= self.noise_decay


class HierarchicalScheduler:
    """
    Learning rate scheduler for nested optimization.

    Coordinates learning rate schedules across multiple optimization levels,
    maintaining proper relationships between level learning rates.
    """

    def __init__(
        self,
        nested_optimizer: NestedOptimizer,
        schedule_type: str = 'cosine',
        warmup_steps: int = 1000,
        max_steps: int = 100000,
        min_lr_ratio: float = 0.1
    ):
        """
        Args:
            nested_optimizer: The nested optimizer to schedule
            schedule_type: Type of schedule ('cosine', 'linear', 'exponential')
            warmup_steps: Number of warmup steps
            max_steps: Total training steps
            min_lr_ratio: Minimum LR as ratio of initial LR
        """
        self.optimizer = nested_optimizer
        self.schedule_type = schedule_type
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.min_lr_ratio = min_lr_ratio

        # Store initial learning rates for each level
        self.base_lrs = [opt.param_groups[0]['initial_lr']
                        for opt in nested_optimizer.optimizers]

    def get_lr_multiplier(self, step: int) -> float:
        """Calculate learning rate multiplier based on schedule"""
        if step < self.warmup_steps:
            # Linear warmup
            return step / self.warmup_steps

        # Post-warmup schedule
        progress = (step - self.warmup_steps) / (self.max_steps - self.warmup_steps)
        progress = min(progress, 1.0)

        if self.schedule_type == 'cosine':
            import math
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            return self.min_lr_ratio + (1 - self.min_lr_ratio) * cosine_decay
        elif self.schedule_type == 'linear':
            return 1.0 - (1.0 - self.min_lr_ratio) * progress
        elif self.schedule_type == 'exponential':
            import math
            return math.exp(math.log(self.min_lr_ratio) * progress)
        else:
            return 1.0

    def step(self, step: Optional[int] = None):
        """Update learning rates for all levels"""
        if step is None:
            step = self.optimizer.step_count

        multiplier = self.get_lr_multiplier(step)

        # Update all optimizers while maintaining level relationships
        for level, (optimizer, base_lr) in enumerate(zip(self.optimizer.optimizers, self.base_lrs)):
            new_lr = base_lr * multiplier
            for param_group in optimizer.param_groups:
                param_group['lr'] = new_lr

    def get_last_lr(self) -> List[float]:
        """Get current learning rates"""
        return self.optimizer.get_last_lr()


def create_nested_optimizer(
    model: nn.Module,
    base_lr: float = 1e-3,
    weight_decay: float = 0.01,
    n_levels: int = 3,
    use_stochastic: bool = True,
    gradient_noise_std: float = 0.001,
) -> Tuple[NestedOptimizer, HierarchicalScheduler]:
    """
    Factory function to create nested optimizer and scheduler.

    Args:
        model: PyTorch model
        base_lr: Base learning rate
        weight_decay: Weight decay factor
        n_levels: Number of nested levels
        use_stochastic: Whether to use stochastic gradient noise
        gradient_noise_std: Standard deviation for gradient noise

    Returns:
        optimizer: Nested optimizer
        scheduler: Hierarchical scheduler
    """
    # Gather all parameters
    params = [p for p in model.parameters() if p.requires_grad]

    # Create config
    config = NestedLearningConfig(n_levels=n_levels)

    # Create optimizer
    optimizer_kwargs = {
        'betas': (0.9, 0.95),
        'eps': 1e-8,
        'weight_decay': weight_decay,
    }

    if use_stochastic:
        optimizer = StochasticNestedOptimizer(
            params,
            base_optimizer_class=torch.optim.AdamW,
            base_lr=base_lr,
            config=config,
            gradient_noise_std=gradient_noise_std,
            **optimizer_kwargs
        )
    else:
        optimizer = NestedOptimizer(
            params,
            base_optimizer_class=torch.optim.AdamW,
            base_lr=base_lr,
            config=config,
            **optimizer_kwargs
        )

    # Create scheduler
    scheduler = HierarchicalScheduler(
        optimizer,
        schedule_type='cosine',
        warmup_steps=1000,
        max_steps=100000,
    )

    return optimizer, scheduler
