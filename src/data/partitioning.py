"""
Data partitioning strategies for distributed training.
Handles splitting data across workers efficiently.
"""

from typing import List, Tuple, Optional
import numpy as np

import torch
from torch.utils.data import Dataset, Subset


class DataPartitioner:
    """
    Utilities for partitioning data across workers.
    """

    @staticmethod
    def partition_by_index(
        dataset: Dataset,
        world_size: int
    ) -> List[Subset]:
        """
        Partition dataset by index (round-robin).

        Args:
            dataset: Dataset to partition
            world_size: Number of partitions

        Returns:
            List of dataset subsets
        """
        partitions = [[] for _ in range(world_size)]

        for idx in range(len(dataset)):
            partitions[idx % world_size].append(idx)

        return [Subset(dataset, indices) for indices in partitions]

    @staticmethod
    def partition_contiguous(
        dataset: Dataset,
        world_size: int
    ) -> List[Subset]:
        """
        Partition dataset into contiguous chunks.

        Args:
            dataset: Dataset to partition
            world_size: Number of partitions

        Returns:
            List of dataset subsets
        """
        n = len(dataset)
        chunk_size = n // world_size
        remainder = n % world_size

        partitions = []
        start = 0

        for i in range(world_size):
            # Distribute remainder among first partitions
            end = start + chunk_size + (1 if i < remainder else 0)
            indices = list(range(start, end))
            partitions.append(Subset(dataset, indices))
            start = end

        return partitions

    @staticmethod
    def partition_stratified(
        dataset: Dataset,
        labels: np.ndarray,
        world_size: int,
        seed: int = 42
    ) -> List[Subset]:
        """
        Partition dataset maintaining class balance.

        Args:
            dataset: Dataset to partition
            labels: Label array for stratification
            world_size: Number of partitions
            seed: Random seed

        Returns:
            List of dataset subsets
        """
        np.random.seed(seed)

        unique_labels = np.unique(labels)
        partitions = [[] for _ in range(world_size)]

        for label in unique_labels:
            # Get indices for this label
            label_indices = np.where(labels == label)[0]
            np.random.shuffle(label_indices)

            # Distribute across partitions
            for idx, sample_idx in enumerate(label_indices):
                partitions[idx % world_size].append(sample_idx)

        return [Subset(dataset, indices) for indices in partitions]

    @staticmethod
    def get_partition_sizes(dataset_size: int, world_size: int) -> List[int]:
        """
        Calculate partition sizes for even distribution.

        Args:
            dataset_size: Total dataset size
            world_size: Number of partitions

        Returns:
            List of partition sizes
        """
        base_size = dataset_size // world_size
        remainder = dataset_size % world_size

        sizes = [base_size] * world_size
        for i in range(remainder):
            sizes[i] += 1

        return sizes

    @staticmethod
    def verify_partition_coverage(
        partitions: List[Subset],
        total_size: int
    ) -> bool:
        """
        Verify that partitions cover entire dataset.

        Args:
            partitions: List of partitions
            total_size: Expected total size

        Returns:
            True if coverage is complete
        """
        all_indices = set()
        for partition in partitions:
            all_indices.update(partition.indices)

        return len(all_indices) == total_size and \
               all_indices == set(range(total_size))

    @staticmethod
    def rebalance_partitions(
        partitions: List[Subset],
        target_size: int
    ) -> List[Subset]:
        """
        Rebalance partitions to target size.

        Args:
            partitions: List of partitions
            target_size: Target size per partition

        Returns:
            Rebalanced partitions
        """
        # Collect all indices
        all_indices = []
        for partition in partitions:
            all_indices.extend(partition.indices)

        # Get the base dataset (assumes all partitions from same dataset)
        base_dataset = partitions[0].dataset

        # Redistribute
        np.random.shuffle(all_indices)
        new_partitions = []

        start = 0
        for i in range(len(partitions)):
            end = min(start + target_size, len(all_indices))
            if start < end:
                new_partitions.append(
                    Subset(base_dataset, all_indices[start:end])
                )
            start = end

        return new_partitions
