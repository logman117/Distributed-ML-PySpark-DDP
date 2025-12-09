"""
Distributed PyTorch Dataset implementations.
Provides datasets optimized for multi-GPU training.
"""

from typing import Tuple, List, Optional, Callable
import numpy as np

import torch
from torch.utils.data import Dataset, IterableDataset


class DistributedDataset(Dataset):
    """
    Dataset optimized for distributed training.
    Supports sharding and efficient data loading.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None
    ):
        """
        Initialize distributed dataset.

        Args:
            X: Feature array
            y: Label array
            transform: Optional transform for features
            target_transform: Optional transform for labels
        """
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y)
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx]
        y = self.y[idx]

        if self.transform is not None:
            x = self.transform(x)

        if self.target_transform is not None:
            y = self.target_transform(y)

        return x, y

    def get_shard(self, rank: int, world_size: int) -> 'DistributedDataset':
        """
        Get a shard of the dataset for a specific rank.

        Args:
            rank: Worker rank
            world_size: Total number of workers

        Returns:
            Sharded dataset
        """
        indices = list(range(rank, len(self), world_size))
        X_shard = self.X[indices].numpy()
        y_shard = self.y[indices].numpy()

        return DistributedDataset(
            X_shard, y_shard,
            self.transform, self.target_transform
        )


class StreamingDataset(IterableDataset):
    """
    Streaming dataset for very large datasets.
    Loads data on-the-fly to avoid memory issues.
    """

    def __init__(
        self,
        data_path: str,
        chunk_size: int = 10000,
        transform: Optional[Callable] = None
    ):
        """
        Initialize streaming dataset.

        Args:
            data_path: Path to data file
            chunk_size: Size of chunks to load
            transform: Optional transform
        """
        self.data_path = data_path
        self.chunk_size = chunk_size
        self.transform = transform

    def __iter__(self):
        """Iterate over dataset in chunks."""
        # This is a placeholder - actual implementation would
        # read from parquet/csv in chunks
        import pandas as pd

        for chunk in pd.read_csv(self.data_path, chunksize=self.chunk_size):
            for idx in range(len(chunk)):
                x = torch.tensor(chunk.iloc[idx, :-1].values, dtype=torch.float32)
                y = torch.tensor(chunk.iloc[idx, -1], dtype=torch.long)

                if self.transform is not None:
                    x = self.transform(x)

                yield x, y


class ShardedDataset(Dataset):
    """
    Dataset with explicit sharding support.
    Each worker only sees its shard of the data.
    """

    def __init__(
        self,
        datasets: List[Dataset],
        rank: int,
        world_size: int
    ):
        """
        Initialize sharded dataset.

        Args:
            datasets: List of dataset shards
            rank: Current worker rank
            world_size: Total number of workers
        """
        if rank >= len(datasets):
            raise ValueError(f"Rank {rank} >= number of shards {len(datasets)}")

        self.dataset = datasets[rank]
        self.rank = rank
        self.world_size = world_size

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.dataset[idx]


class CachedDataset(Dataset):
    """
    Dataset with caching for repeated access.
    Useful when transforms are expensive.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        cache_size: int = 10000
    ):
        """
        Initialize cached dataset.

        Args:
            base_dataset: Underlying dataset
            cache_size: Maximum cache size
        """
        self.base_dataset = base_dataset
        self.cache_size = cache_size
        self.cache = {}

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if idx in self.cache:
            return self.cache[idx]

        item = self.base_dataset[idx]

        if len(self.cache) < self.cache_size:
            self.cache[idx] = item

        return item

    def clear_cache(self):
        """Clear the cache."""
        self.cache.clear()
