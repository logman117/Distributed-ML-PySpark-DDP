"""
PyTorch Distributed Data Parallel (DDP) Trainer.
Handles multi-GPU training with automatic gradient synchronization.
"""

import os
from typing import Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler


class DDPTrainer:
    """
    Multi-GPU distributed trainer using PyTorch DDP.
    Handles process group initialization, model wrapping, and gradient sync.
    """

    def __init__(
        self,
        model: nn.Module,
        local_rank: int,
        world_size: int,
        backend: str = 'nccl'
    ):
        """
        Initialize DDP trainer.

        Args:
            model: PyTorch model to train
            local_rank: Rank of current process (0 to world_size-1)
            world_size: Total number of processes (GPUs)
            backend: Distributed backend ('nccl' for GPU, 'gloo' for CPU)
        """
        self.local_rank = local_rank
        self.world_size = world_size
        self.backend = backend
        self._distributed = False

        # Check if already distributed
        if dist.is_initialized():
            self._distributed = True
        # Initialize process group if world_size > 1 and not initialized
        elif world_size > 1:
            try:
                self._init_process_group()
                self._distributed = True
            except Exception:
                # Fall back to non-distributed mode
                self._distributed = False

        # Set device
        self.device = self._get_device()

        # Wrap model (DDP only if actually distributed)
        self.model = self._wrap_model(model)

    def _init_process_group(self):
        """Initialize the distributed process group."""
        dist.init_process_group(
            backend=self.backend,
            init_method='env://',
            world_size=self.world_size,
            rank=self.local_rank
        )

    def _get_device(self) -> torch.device:
        """Get the appropriate device for this rank."""
        if torch.cuda.is_available() and self.backend == 'nccl':
            torch.cuda.set_device(self.local_rank)
            return torch.device(f'cuda:{self.local_rank}')
        return torch.device('cpu')

    def _wrap_model(self, model: nn.Module) -> nn.Module:
        """Wrap model with DDP for distributed training."""
        model = model.to(self.device)

        # Only wrap with DDP if actually in distributed mode with CUDA and multi-GPU
        if self._distributed and torch.cuda.is_available() and self.world_size > 1 and dist.is_initialized():
            model = DDP(
                model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=False
            )

        return model

    def create_distributed_dataloader(
        self,
        dataset: Dataset,
        batch_size: int = 256,
        num_workers: int = 4,
        shuffle: bool = True,
        pin_memory: bool = True,
        persistent_workers: bool = False
    ) -> DataLoader:
        """
        Create dataloader with distributed sampler.

        Args:
            dataset: PyTorch dataset
            batch_size: Batch size per GPU
            num_workers: Number of data loading workers
            shuffle: Whether to shuffle data
            pin_memory: Pin memory for faster GPU transfer
            persistent_workers: Keep workers alive between epochs

        Returns:
            DataLoader with DistributedSampler
        """
        sampler = DistributedSampler(
            dataset,
            num_replicas=self.world_size,
            rank=self.local_rank,
            shuffle=shuffle
        )

        # Only use persistent_workers if num_workers > 0
        use_persistent = persistent_workers and num_workers > 0

        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory and torch.cuda.is_available(),
            persistent_workers=use_persistent,
            drop_last=True  # Important for DDP to avoid uneven batches
        )

    def train_epoch(
        self,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module
    ) -> float:
        """
        Train one epoch with automatic gradient synchronization.

        Args:
            dataloader: DataLoader with DistributedSampler
            optimizer: Optimizer
            criterion: Loss function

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

            output = self.model(data)
            loss = criterion(output, target)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)

        # Reduce loss across all workers
        avg_loss = self.reduce_metric(avg_loss, op='mean')

        return avg_loss

    def evaluate(
        self,
        dataloader: DataLoader,
        criterion: Optional[nn.Module] = None
    ) -> Tuple[float, float]:
        """
        Evaluate model on dataset.

        Args:
            dataloader: DataLoader for evaluation
            criterion: Loss function (optional)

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

                output = self.model(data)
                loss = criterion(output, target)

                total_loss += loss.item()
                pred = output.argmax(dim=1)
                correct += (pred == target).sum().item()
                total += target.size(0)

        avg_loss = total_loss / max(len(dataloader), 1)
        accuracy = correct / max(total, 1)

        # Reduce metrics across all workers
        avg_loss = self.reduce_metric(avg_loss, op='mean')
        accuracy = self.reduce_metric(accuracy, op='mean')

        return avg_loss, accuracy

    def reduce_metric(self, metric: float, op: str = 'mean') -> float:
        """
        All-reduce metric across all workers.

        Args:
            metric: Metric value to reduce
            op: Reduction operation ('sum' or 'mean')

        Returns:
            Reduced metric value
        """
        # Skip reduction if single worker or not truly distributed
        if self.world_size == 1 or not self._distributed or not dist.is_initialized():
            return metric

        tensor = torch.tensor([metric], device=self.device)

        try:
            if op == 'sum':
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            else:  # mean
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
                tensor /= self.world_size
        except (RuntimeError, ValueError):
            # If distributed is not properly initialized, just return the metric
            return metric

        return tensor.item()

    def save_checkpoint(
        self,
        epoch: int,
        optimizer: torch.optim.Optimizer,
        path: str,
        scheduler: Optional[Any] = None,
        metrics: Optional[Dict[str, float]] = None
    ):
        """
        Save distributed checkpoint (only from rank 0).

        Args:
            epoch: Current epoch number
            optimizer: Optimizer with state
            path: Path to save checkpoint
            scheduler: Optional learning rate scheduler
            metrics: Optional metrics dictionary
        """
        # Synchronize all workers before saving
        if dist.is_initialized():
            try:
                dist.barrier()
            except RuntimeError:
                pass

        # Only rank 0 saves
        if self.local_rank != 0:
            return

        # Get model state dict (handle DDP wrapper)
        if isinstance(self.model, DDP):
            model_state = self.model.module.state_dict()
        else:
            model_state = self.model.state_dict()

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model_state,
            'optimizer_state_dict': optimizer.state_dict(),
        }

        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()

        if metrics is not None:
            checkpoint['metrics'] = metrics

        # Ensure directory exists
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)

        torch.save(checkpoint, path)

    def load_checkpoint(
        self,
        path: str,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None
    ) -> int:
        """
        Load checkpoint with proper broadcasting.

        Args:
            path: Path to checkpoint file
            optimizer: Optional optimizer to restore state
            scheduler: Optional scheduler to restore state

        Returns:
            Epoch number from checkpoint
        """
        # Synchronize all workers
        if dist.is_initialized():
            try:
                dist.barrier()
            except RuntimeError:
                pass

        checkpoint = torch.load(path, map_location=self.device)

        # Load model state (handle DDP wrapper)
        if isinstance(self.model, DDP):
            self.model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint['model_state_dict'])

        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        return checkpoint['epoch']

    def scale_learning_rate(
        self,
        base_lr: float,
        base_batch_size: int,
        effective_batch_size: int
    ) -> float:
        """
        Apply linear learning rate scaling rule.

        The linear scaling rule: when batch size is multiplied by k,
        learning rate should also be multiplied by k.

        Args:
            base_lr: Base learning rate for base_batch_size
            base_batch_size: Reference batch size
            effective_batch_size: Actual effective batch size (batch * world_size)

        Returns:
            Scaled learning rate
        """
        return base_lr * (effective_batch_size / base_batch_size)

    def cleanup(self):
        """Clean up distributed process group."""
        if dist.is_initialized():
            dist.destroy_process_group()

    def get_model(self) -> nn.Module:
        """Get the underlying model (unwrapped from DDP)."""
        if isinstance(self.model, DDP):
            return self.model.module
        return self.model

    def is_main_process(self) -> bool:
        """Check if this is the main process (rank 0)."""
        return self.local_rank == 0

    def log(self, message: str):
        """Log message only from main process."""
        if self.is_main_process():
            print(message)
