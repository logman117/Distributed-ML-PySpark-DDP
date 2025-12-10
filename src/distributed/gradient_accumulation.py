"""
Gradient Accumulation DDP Trainer.
Enables training with larger effective batch sizes than GPU memory allows.
"""

from typing import Optional, Callable, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

from .ddp_trainer import DDPTrainer


class GradientAccumulationDDP(DDPTrainer):
    """
    DDP trainer with gradient accumulation for simulating larger batches.
    Effective batch = batch_size * world_size * accumulation_steps
    """

    def __init__(
        self,
        model: nn.Module,
        local_rank: int,
        world_size: int,
        accumulation_steps: int = 1,
        backend: str = 'nccl'
    ):
        """
        Initialize gradient accumulation trainer.

        Args:
            model: PyTorch model
            local_rank: Local process rank
            world_size: Total number of processes
            accumulation_steps: Number of micro-batches to accumulate
            backend: Distributed backend
        """
        super().__init__(model, local_rank, world_size, backend)
        self.accumulation_steps = accumulation_steps
        self._scaler = None  # For mixed precision

    def get_effective_batch_size(self, micro_batch_size: int) -> int:
        """
        Calculate effective global batch size.

        Args:
            micro_batch_size: Batch size per micro-step

        Returns:
            Effective batch size = micro_batch * world_size * accumulation_steps
        """
        return micro_batch_size * self.world_size * self.accumulation_steps

    def scale_learning_rate(
        self,
        base_lr: float,
        base_batch_size: int,
        micro_batch_size: Optional[int] = None
    ) -> float:
        """
        Apply linear learning rate scaling rule.

        When effective batch size increases, learning rate should scale linearly.

        Args:
            base_lr: Base learning rate for base_batch_size
            base_batch_size: Reference batch size
            micro_batch_size: Current micro-batch size (defaults to base_batch_size)

        Returns:
            Scaled learning rate
        """
        if micro_batch_size is None:
            micro_batch_size = base_batch_size

        effective_batch_size = self.get_effective_batch_size(micro_batch_size)
        return base_lr * (effective_batch_size / base_batch_size)

    def get_warmup_lr(
        self,
        base_lr: float,
        warmup_steps: int,
        current_step: int
    ) -> float:
        """
        Calculate learning rate during linear warmup.

        Args:
            base_lr: Target learning rate after warmup
            warmup_steps: Total number of warmup steps
            current_step: Current training step

        Returns:
            Warmup learning rate
        """
        if current_step >= warmup_steps:
            return base_lr
        return base_lr * (current_step / warmup_steps)

    def scale_loss_for_accumulation(
        self,
        criterion: nn.Module
    ) -> Callable:
        """
        Create a loss wrapper that scales for gradient accumulation.

        Args:
            criterion: Original loss function

        Returns:
            Scaled loss function wrapper
        """
        accumulation_steps = self.accumulation_steps

        class ScaledLoss(nn.Module):
            def __init__(self, base_criterion, scale):
                super().__init__()
                self.base_criterion = base_criterion
                self.scale = scale

            def forward(self, input, target):
                return self.base_criterion(input, target) / self.scale

        return ScaledLoss(criterion, accumulation_steps)

    def clip_gradients(self, max_norm: float) -> float:
        """
        Clip gradients by global norm.

        Args:
            max_norm: Maximum gradient norm

        Returns:
            Total gradient norm before clipping
        """
        return torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm
        )

    def train_epoch(
        self,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        max_grad_norm: Optional[float] = None
    ) -> float:
        """
        Train one epoch with gradient accumulation.

        Args:
            dataloader: DataLoader with DistributedSampler
            optimizer: Optimizer
            criterion: Loss function
            max_grad_norm: Optional gradient clipping threshold

        Returns:
            Average loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        optimizer.zero_grad()

        for batch_idx, (data, target) in enumerate(dataloader):
            data = data.to(self.device)
            target = target.to(self.device)

            # Forward pass
            output = self.model(data)
            loss = criterion(output, target)

            # Scale loss for accumulation
            loss = loss / self.accumulation_steps
            loss.backward()

            total_loss += loss.item() * self.accumulation_steps
            num_batches += 1

            # Step optimizer every accumulation_steps
            if (batch_idx + 1) % self.accumulation_steps == 0:
                if max_grad_norm is not None:
                    self.clip_gradients(max_grad_norm)
                optimizer.step()
                optimizer.zero_grad()

        # Handle remaining batches
        if num_batches % self.accumulation_steps != 0:
            if max_grad_norm is not None:
                self.clip_gradients(max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()

        avg_loss = total_loss / max(num_batches, 1)
        avg_loss = self.reduce_metric(avg_loss, op='mean')

        return avg_loss

    def train_epoch_with_amp(
        self,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        max_grad_norm: Optional[float] = None
    ) -> float:
        """
        Train one epoch with gradient accumulation and automatic mixed precision.

        Args:
            dataloader: DataLoader with DistributedSampler
            optimizer: Optimizer
            criterion: Loss function
            max_grad_norm: Optional gradient clipping threshold

        Returns:
            Average loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        # Initialize scaler if needed
        if self._scaler is None:
            self._scaler = GradScaler('cuda', enabled=torch.cuda.is_available())

        optimizer.zero_grad()

        for batch_idx, (data, target) in enumerate(dataloader):
            data = data.to(self.device)
            target = target.to(self.device)

            # Forward pass with autocast
            with autocast('cuda', enabled=torch.cuda.is_available()):
                output = self.model(data)
                loss = criterion(output, target)
                loss = loss / self.accumulation_steps

            # Backward pass with scaled gradients
            self._scaler.scale(loss).backward()

            total_loss += loss.item() * self.accumulation_steps
            num_batches += 1

            # Step optimizer every accumulation_steps
            if (batch_idx + 1) % self.accumulation_steps == 0:
                if max_grad_norm is not None:
                    self._scaler.unscale_(optimizer)
                    self.clip_gradients(max_grad_norm)

                self._scaler.step(optimizer)
                self._scaler.update()
                optimizer.zero_grad()

        # Handle remaining batches
        if num_batches % self.accumulation_steps != 0:
            if max_grad_norm is not None:
                self._scaler.unscale_(optimizer)
                self.clip_gradients(max_grad_norm)

            self._scaler.step(optimizer)
            self._scaler.update()
            optimizer.zero_grad()

        avg_loss = total_loss / max(num_batches, 1)
        avg_loss = self.reduce_metric(avg_loss, op='mean')

        return avg_loss

    def train_step(
        self,
        batch: tuple,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        step: int
    ) -> float:
        """
        Single training step with accumulation tracking.

        Args:
            batch: Tuple of (data, target)
            optimizer: Optimizer
            criterion: Loss function
            step: Current step number

        Returns:
            Loss value for this step
        """
        data, target = batch
        data = data.to(self.device)
        target = target.to(self.device)

        # Forward pass
        output = self.model(data)
        loss = criterion(output, target)

        # Scale loss for accumulation
        scaled_loss = loss / self.accumulation_steps
        scaled_loss.backward()

        # Step optimizer every accumulation_steps
        if (step + 1) % self.accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

        return loss.item()
