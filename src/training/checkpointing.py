"""
Fault-tolerant checkpointing for distributed training.
Handles save/load with proper synchronization across workers.
"""

import os
from pathlib import Path
from typing import Optional, Dict, Any, List
import glob
import re

import torch
import torch.nn as nn
import torch.distributed as dist


class DistributedCheckpointer:
    """
    Fault-tolerant checkpointing for distributed training.
    Handles save/load with proper synchronization across workers.
    """

    def __init__(
        self,
        checkpoint_dir: str,
        save_freq: int = 10,
        max_checkpoints: int = 5
    ):
        """
        Initialize checkpointer.

        Args:
            checkpoint_dir: Directory to save checkpoints
            save_freq: Frequency of checkpoint saves (epochs)
            max_checkpoints: Maximum number of checkpoints to keep
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.save_freq = save_freq
        self.max_checkpoints = max_checkpoints

    def should_save(self, epoch: int) -> bool:
        """
        Check if checkpoint should be saved at this epoch.

        Args:
            epoch: Current epoch number

        Returns:
            True if checkpoint should be saved
        """
        return epoch % self.save_freq == 0

    def save(
        self,
        epoch: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        metrics: Dict[str, float],
        rank: int
    ):
        """
        Save checkpoint (only from rank 0, but sync first).

        Args:
            epoch: Current epoch number
            model: Model to save
            optimizer: Optimizer with state
            scheduler: Optional learning rate scheduler
            metrics: Dictionary of metrics
            rank: Current process rank
        """
        # Synchronize all workers before saving
        if dist.is_initialized():
            try:
                dist.barrier()
            except RuntimeError:
                pass

        # Only rank 0 saves
        if rank != 0:
            return

        # Handle DDP wrapper
        from torch.nn.parallel import DistributedDataParallel as DDP
        if isinstance(model, DDP):
            model_state = model.module.state_dict()
        else:
            model_state = model.state_dict()

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model_state,
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics
        }

        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()

        # Save checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch:04d}.pt"
        torch.save(checkpoint, checkpoint_path)

        # Cleanup old checkpoints
        self.cleanup_old_checkpoints()

    def load_latest(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer],
        scheduler: Optional[Any],
        rank: int
    ) -> Optional[int]:
        """
        Load latest checkpoint and broadcast to all workers.

        Args:
            model: Model to load state into
            optimizer: Optional optimizer to restore state
            scheduler: Optional scheduler to restore state
            rank: Current process rank

        Returns:
            Epoch number from checkpoint, or None if no checkpoint
        """
        # Synchronize all workers
        if dist.is_initialized():
            try:
                dist.barrier()
            except RuntimeError:
                pass

        checkpoint_path = self.get_latest_checkpoint_path()

        if checkpoint_path is None:
            return None

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu')

        # Handle DDP wrapper
        from torch.nn.parallel import DistributedDataParallel as DDP
        if isinstance(model, DDP):
            model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint['model_state_dict'])

        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        return checkpoint['epoch']

    def load_checkpoint(
        self,
        path: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None
    ) -> int:
        """
        Load specific checkpoint.

        Args:
            path: Path to checkpoint file
            model: Model to load state into
            optimizer: Optional optimizer
            scheduler: Optional scheduler

        Returns:
            Epoch number from checkpoint
        """
        checkpoint = torch.load(path, map_location='cpu')

        from torch.nn.parallel import DistributedDataParallel as DDP
        if isinstance(model, DDP):
            model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint['model_state_dict'])

        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        return checkpoint['epoch']

    def get_latest_checkpoint_path(self) -> Optional[str]:
        """
        Get path to the latest checkpoint.

        Returns:
            Path to latest checkpoint or None
        """
        checkpoint_files = list(self.checkpoint_dir.glob("checkpoint_*.pt"))

        if not checkpoint_files:
            return None

        # Sort by epoch number
        def extract_epoch(path):
            match = re.search(r'epoch_(\d+)', path.stem)
            if match:
                return int(match.group(1))
            return 0

        checkpoint_files.sort(key=extract_epoch, reverse=True)
        return str(checkpoint_files[0])

    def get_all_checkpoints(self) -> List[str]:
        """
        Get all checkpoint paths sorted by epoch.

        Returns:
            List of checkpoint paths
        """
        checkpoint_files = list(self.checkpoint_dir.glob("checkpoint_*.pt"))

        def extract_epoch(path):
            match = re.search(r'epoch_(\d+)', path.stem)
            if match:
                return int(match.group(1))
            return 0

        checkpoint_files.sort(key=extract_epoch)
        return [str(f) for f in checkpoint_files]

    def cleanup_old_checkpoints(self):
        """Remove old checkpoints keeping only max_checkpoints."""
        checkpoint_files = self.get_all_checkpoints()

        if len(checkpoint_files) > self.max_checkpoints:
            # Remove oldest checkpoints
            files_to_remove = checkpoint_files[:-self.max_checkpoints]
            for f in files_to_remove:
                try:
                    os.remove(f)
                except OSError:
                    pass

    def has_checkpoint(self) -> bool:
        """Check if any checkpoint exists."""
        return self.get_latest_checkpoint_path() is not None

    def get_metrics_from_checkpoint(self, path: str) -> Dict[str, float]:
        """
        Get metrics from a checkpoint file.

        Args:
            path: Path to checkpoint

        Returns:
            Dictionary of metrics
        """
        checkpoint = torch.load(path, map_location='cpu')
        return checkpoint.get('metrics', {})


class BestModelCheckpointer(DistributedCheckpointer):
    """
    Checkpointer that also saves the best model.
    """

    def __init__(
        self,
        checkpoint_dir: str,
        save_freq: int = 10,
        max_checkpoints: int = 5,
        metric_name: str = 'loss',
        mode: str = 'min'
    ):
        """
        Initialize best model checkpointer.

        Args:
            checkpoint_dir: Directory for checkpoints
            save_freq: Checkpoint frequency
            max_checkpoints: Maximum checkpoints to keep
            metric_name: Metric to track for best model
            mode: 'min' or 'max' for metric
        """
        super().__init__(checkpoint_dir, save_freq, max_checkpoints)
        self.metric_name = metric_name
        self.mode = mode
        self.best_metric = float('inf') if mode == 'min' else float('-inf')

    def save(
        self,
        epoch: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any],
        metrics: Dict[str, float],
        rank: int
    ):
        """Save checkpoint and update best model if needed."""
        # Regular save
        super().save(epoch, model, optimizer, scheduler, metrics, rank)

        # Check if this is the best model
        if rank != 0:
            return

        current_metric = metrics.get(self.metric_name)
        if current_metric is None:
            return

        is_best = False
        if self.mode == 'min' and current_metric < self.best_metric:
            is_best = True
        elif self.mode == 'max' and current_metric > self.best_metric:
            is_best = True

        if is_best:
            self.best_metric = current_metric
            self._save_best_model(model, metrics)

    def _save_best_model(
        self,
        model: nn.Module,
        metrics: Dict[str, float]
    ):
        """Save the best model."""
        from torch.nn.parallel import DistributedDataParallel as DDP

        if isinstance(model, DDP):
            model_state = model.module.state_dict()
        else:
            model_state = model.state_dict()

        best_path = self.checkpoint_dir / "best_model.pt"
        torch.save({
            'model_state_dict': model_state,
            'metrics': metrics,
            'best_metric': self.best_metric
        }, best_path)

    def load_best_model(self, model: nn.Module) -> Dict[str, float]:
        """
        Load the best model.

        Args:
            model: Model to load state into

        Returns:
            Metrics from best model
        """
        best_path = self.checkpoint_dir / "best_model.pt"

        if not best_path.exists():
            raise FileNotFoundError("No best model checkpoint found")

        checkpoint = torch.load(best_path, map_location='cpu')

        from torch.nn.parallel import DistributedDataParallel as DDP
        if isinstance(model, DDP):
            model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint['model_state_dict'])

        return checkpoint.get('metrics', {})
