"""
High-level distributed trainer combining all components.
"""

from typing import Optional, Dict, Any, Callable
import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Handle imports for both package and direct execution
try:
    from distributed.ddp_trainer import DDPTrainer
    from distributed.gradient_accumulation import GradientAccumulationDDP
    from distributed.mixed_precision import MixedPrecisionDDP
    from training.checkpointing import DistributedCheckpointer, BestModelCheckpointer
except ImportError:
    from ..distributed.ddp_trainer import DDPTrainer
    from ..distributed.gradient_accumulation import GradientAccumulationDDP
    from ..distributed.mixed_precision import MixedPrecisionDDP
    from .checkpointing import DistributedCheckpointer, BestModelCheckpointer


class DistributedTrainer:
    """
    High-level trainer combining DDP, gradient accumulation,
    mixed precision, and checkpointing.
    """

    def __init__(
        self,
        model: nn.Module,
        local_rank: int = 0,
        world_size: int = 1,
        backend: str = 'nccl',
        accumulation_steps: int = 1,
        use_amp: bool = True,
        checkpoint_dir: str = "checkpoints",
        save_freq: int = 10,
        max_checkpoints: int = 5
    ):
        """
        Initialize trainer.

        Args:
            model: PyTorch model
            local_rank: Local process rank
            world_size: Total number of processes
            backend: Distributed backend
            accumulation_steps: Gradient accumulation steps
            use_amp: Use automatic mixed precision
            checkpoint_dir: Directory for checkpoints
            save_freq: Checkpoint save frequency
            max_checkpoints: Maximum checkpoints to keep
        """
        self.local_rank = local_rank
        self.world_size = world_size
        self.accumulation_steps = accumulation_steps
        self.use_amp = use_amp

        # Initialize appropriate trainer
        if use_amp and accumulation_steps > 1:
            # Combined AMP and accumulation
            self._trainer = GradientAccumulationDDP(
                model=model,
                local_rank=local_rank,
                world_size=world_size,
                accumulation_steps=accumulation_steps,
                backend=backend
            )
            self._use_amp_training = True
        elif use_amp:
            self._trainer = MixedPrecisionDDP(
                model=model,
                local_rank=local_rank,
                world_size=world_size,
                backend=backend
            )
            self._use_amp_training = False
        elif accumulation_steps > 1:
            self._trainer = GradientAccumulationDDP(
                model=model,
                local_rank=local_rank,
                world_size=world_size,
                accumulation_steps=accumulation_steps,
                backend=backend
            )
            self._use_amp_training = False
        else:
            self._trainer = DDPTrainer(
                model=model,
                local_rank=local_rank,
                world_size=world_size,
                backend=backend
            )
            self._use_amp_training = False

        # Initialize checkpointer
        self.checkpointer = BestModelCheckpointer(
            checkpoint_dir=checkpoint_dir,
            save_freq=save_freq,
            max_checkpoints=max_checkpoints
        )

        self._best_metric = float('inf')

    @property
    def model(self) -> nn.Module:
        """Get the model."""
        return self._trainer.model

    @property
    def device(self) -> torch.device:
        """Get the device."""
        return self._trainer.device

    def create_dataloader(
        self,
        dataset: Dataset,
        batch_size: int = 64,
        num_workers: int = 4,
        shuffle: bool = True
    ) -> DataLoader:
        """Create distributed dataloader."""
        return self._trainer.create_distributed_dataloader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=shuffle
        )

    def train_epoch(
        self,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        max_grad_norm: Optional[float] = None
    ) -> float:
        """
        Train one epoch.

        Args:
            dataloader: Training dataloader
            optimizer: Optimizer
            criterion: Loss function
            max_grad_norm: Gradient clipping threshold

        Returns:
            Average training loss
        """
        if self._use_amp_training:
            return self._trainer.train_epoch_with_amp(
                dataloader, optimizer, criterion, max_grad_norm
            )
        elif hasattr(self._trainer, 'accumulation_steps') and self._trainer.accumulation_steps > 1:
            return self._trainer.train_epoch(
                dataloader, optimizer, criterion, max_grad_norm
            )
        else:
            return self._trainer.train_epoch(
                dataloader, optimizer, criterion
            )

    def evaluate(
        self,
        dataloader: DataLoader,
        criterion: Optional[nn.Module] = None
    ) -> Dict[str, float]:
        """
        Evaluate model.

        Args:
            dataloader: Evaluation dataloader
            criterion: Loss function

        Returns:
            Dictionary of metrics
        """
        loss, accuracy = self._trainer.evaluate(dataloader, criterion)
        return {
            'loss': loss,
            'accuracy': accuracy
        }

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        num_epochs: int,
        scheduler: Optional[Any] = None,
        max_grad_norm: Optional[float] = None,
        callback: Optional[Callable] = None
    ) -> Dict[str, list]:
        """
        Full training loop.

        Args:
            train_loader: Training dataloader
            val_loader: Validation dataloader
            optimizer: Optimizer
            criterion: Loss function
            num_epochs: Number of epochs
            scheduler: Learning rate scheduler
            max_grad_norm: Gradient clipping threshold
            callback: Optional callback function

        Returns:
            Dictionary of training history
        """
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_accuracy': []
        }

        start_epoch = 0

        # Try to resume from checkpoint
        if self.checkpointer.has_checkpoint():
            start_epoch = self.checkpointer.load_latest(
                model=self.model,
                optimizer=optimizer,
                scheduler=scheduler,
                rank=self.local_rank
            )
            self.log(f"Resuming from epoch {start_epoch}")

        for epoch in range(start_epoch, num_epochs):
            # Set epoch for distributed sampler
            train_loader.sampler.set_epoch(epoch)

            # Train
            train_loss = self.train_epoch(
                train_loader, optimizer, criterion, max_grad_norm
            )

            # Evaluate
            val_metrics = self.evaluate(val_loader, criterion)

            # Record history
            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_metrics['loss'])
            history['val_accuracy'].append(val_metrics['accuracy'])

            # Log
            self.log(
                f"Epoch {epoch + 1}/{num_epochs} - "
                f"Train Loss: {train_loss:.4f} - "
                f"Val Loss: {val_metrics['loss']:.4f} - "
                f"Val Acc: {val_metrics['accuracy']:.4f}"
            )

            # Save checkpoint
            if self.checkpointer.should_save(epoch + 1):
                self.checkpointer.save(
                    epoch=epoch + 1,
                    model=self.model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    metrics=val_metrics,
                    rank=self.local_rank
                )

            # Step scheduler
            if scheduler is not None:
                scheduler.step()

            # Callback
            if callback is not None:
                callback(epoch, train_loss, val_metrics)

        return history

    def save_model(self, path: str):
        """Save model to path."""
        model = self._trainer.get_model()
        torch.save(model.state_dict(), path)

    def load_model(self, path: str):
        """Load model from path."""
        model = self._trainer.get_model()
        model.load_state_dict(torch.load(path, map_location=self.device))

    def log(self, message: str):
        """Log message (only from rank 0)."""
        if self.local_rank == 0:
            print(message)

    def cleanup(self):
        """Cleanup distributed resources."""
        self._trainer.cleanup()
