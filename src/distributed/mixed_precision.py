"""
Mixed Precision DDP Trainer.
Uses FP16 for forward/backward passes and FP32 for weight updates.
Provides ~2x speedup on modern GPUs with minimal accuracy loss.
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

from .ddp_trainer import DDPTrainer


class MixedPrecisionDDP(DDPTrainer):
    """
    DDP with automatic mixed precision (AMP) for 2x speedup.
    Uses FP16 for forward/backward, FP32 for weight updates.
    """

    def __init__(
        self,
        model: nn.Module,
        local_rank: int,
        world_size: int,
        backend: str = 'nccl',
        init_scale: float = 65536.0,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000
    ):
        """
        Initialize mixed precision trainer.

        Args:
            model: PyTorch model
            local_rank: Local process rank
            world_size: Total number of processes
            backend: Distributed backend
            init_scale: Initial loss scale for GradScaler
            growth_factor: Factor to increase scale
            backoff_factor: Factor to decrease scale on overflow
            growth_interval: Steps between scale increases
        """
        super().__init__(model, local_rank, world_size, backend)

        # Check if CUDA is available for AMP
        self.use_amp = torch.cuda.is_available()

        # Initialize GradScaler with device type
        self.scaler = GradScaler(
            'cuda' if self.use_amp else 'cpu',
            init_scale=init_scale,
            growth_factor=growth_factor,
            backoff_factor=backoff_factor,
            growth_interval=growth_interval,
            enabled=self.use_amp
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass (without autocast - use forward_with_amp for AMP).

        Args:
            x: Input tensor

        Returns:
            Model output
        """
        return self.model(x)

    def forward_with_amp(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        criterion: nn.Module
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with automatic mixed precision.

        Args:
            x: Input tensor
            target: Target tensor
            criterion: Loss function

        Returns:
            Tuple of (loss, output)
        """
        x = x.to(self.device)
        target = target.to(self.device)

        with autocast('cuda', enabled=self.use_amp):
            output = self.model(x)
            loss = criterion(output, target)

        return loss, output

    def backward_with_amp(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module
    ) -> float:
        """
        Backward pass with gradient scaling.

        Args:
            x: Input tensor
            target: Target tensor
            optimizer: Optimizer
            criterion: Loss function

        Returns:
            Loss value
        """
        x = x.to(self.device)
        target = target.to(self.device)

        optimizer.zero_grad()

        with autocast('cuda', enabled=self.use_amp):
            output = self.model(x)
            loss = criterion(output, target)

        # Scale loss and backward
        self.scaler.scale(loss).backward()

        # Unscale and step
        self.scaler.step(optimizer)
        self.scaler.update()

        return loss.item()

    def train_step(
        self,
        x: torch.Tensor,
        target: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        max_grad_norm: Optional[float] = None
    ) -> float:
        """
        Single training step with AMP.

        Args:
            x: Input tensor
            target: Target tensor
            optimizer: Optimizer
            criterion: Loss function
            max_grad_norm: Optional gradient clipping threshold

        Returns:
            Loss value
        """
        x = x.to(self.device)
        target = target.to(self.device)

        optimizer.zero_grad()

        with autocast('cuda', enabled=self.use_amp):
            output = self.model(x)
            loss = criterion(output, target)

        # Scale loss and backward
        self.scaler.scale(loss).backward()

        # Optionally clip gradients
        if max_grad_norm is not None:
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)

        # Step and update
        self.scaler.step(optimizer)
        self.scaler.update()

        return loss.item()

    def train_epoch(
        self,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        max_grad_norm: Optional[float] = None
    ) -> float:
        """
        Full epoch with mixed precision training.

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

        for batch_idx, (data, target) in enumerate(dataloader):
            data = data.to(self.device)
            target = target.to(self.device)

            optimizer.zero_grad()

            # Forward with autocast
            with autocast('cuda', enabled=self.use_amp):
                output = self.model(data)
                loss = criterion(output, target)

            # Backward with scaled gradients
            self.scaler.scale(loss).backward()

            # Optionally clip gradients
            if max_grad_norm is not None:
                self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)

            # Step optimizer
            self.scaler.step(optimizer)
            self.scaler.update()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        avg_loss = self.reduce_metric(avg_loss, op='mean')

        return avg_loss

    def evaluate(
        self,
        dataloader: DataLoader,
        criterion: Optional[nn.Module] = None
    ) -> Tuple[float, float]:
        """
        Evaluate model with autocast for consistency.

        Args:
            dataloader: DataLoader for evaluation
            criterion: Loss function

        Returns:
            Tuple of (average loss, accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        if criterion is None:
            criterion = nn.CrossEntropyLoss()

        with torch.no_grad():
            for data, target in dataloader:
                data = data.to(self.device)
                target = target.to(self.device)

                with autocast('cuda', enabled=self.use_amp):
                    output = self.model(data)
                    loss = criterion(output, target)

                total_loss += loss.item()
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += target.size(0)

        avg_loss = total_loss / max(len(dataloader), 1)
        accuracy = correct / max(total, 1)

        # Reduce across workers
        avg_loss = self.reduce_metric(avg_loss, op='mean')
        accuracy = self.reduce_metric(accuracy, op='mean')

        return avg_loss, accuracy

    def get_loss_scale(self) -> float:
        """
        Get current loss scale from GradScaler.

        Returns:
            Current loss scale value
        """
        return self.scaler.get_scale()

    def is_scale_growth_due(self) -> bool:
        """
        Check if scaler is due for growth.

        Returns:
            True if scale increase is pending
        """
        return self.scaler._growth_tracker == 0

    def get_scaler_state(self) -> dict:
        """
        Get GradScaler state for checkpointing.

        Returns:
            Scaler state dict
        """
        return self.scaler.state_dict()

    def load_scaler_state(self, state_dict: dict):
        """
        Load GradScaler state from checkpoint.

        Args:
            state_dict: Saved scaler state
        """
        self.scaler.load_state_dict(state_dict)

    def save_checkpoint(
        self,
        epoch: int,
        optimizer: torch.optim.Optimizer,
        path: str,
        scheduler=None,
        metrics: Optional[dict] = None
    ):
        """
        Save checkpoint including scaler state.

        Args:
            epoch: Current epoch
            optimizer: Optimizer
            path: Save path
            scheduler: Optional scheduler
            metrics: Optional metrics
        """
        # Use parent implementation and add scaler state
        import os
        import torch.distributed as dist

        if dist.is_initialized():
            try:
                dist.barrier()
            except RuntimeError:
                pass

        if self.local_rank != 0:
            return

        # Get model state (handle DDP wrapper)
        from torch.nn.parallel import DistributedDataParallel as DDP
        if isinstance(self.model, DDP):
            model_state = self.model.module.state_dict()
        else:
            model_state = self.model.state_dict()

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model_state,
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
        }

        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()

        if metrics is not None:
            checkpoint['metrics'] = metrics

        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save(checkpoint, path)

    def load_checkpoint(
        self,
        path: str,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler=None
    ) -> int:
        """
        Load checkpoint including scaler state.

        Args:
            path: Checkpoint path
            optimizer: Optional optimizer
            scheduler: Optional scheduler

        Returns:
            Epoch number
        """
        import torch.distributed as dist

        if dist.is_initialized():
            try:
                dist.barrier()
            except RuntimeError:
                pass

        checkpoint = torch.load(path, map_location=self.device)

        # Load model state
        from torch.nn.parallel import DistributedDataParallel as DDP
        if isinstance(self.model, DDP):
            self.model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint['model_state_dict'])

        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        return checkpoint['epoch']
