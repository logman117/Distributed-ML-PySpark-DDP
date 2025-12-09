"""
Utilities for distributed communication patterns.
Handles all-reduce, broadcast, gather operations across workers.
"""

from typing import List, Optional

import torch
import torch.distributed as dist


class CommunicationUtils:
    """
    Utilities for distributed communication patterns.
    Handles all-reduce, broadcast, gather operations.
    """

    @staticmethod
    def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
        """
        All-reduce tensor and compute sum across all workers.

        Args:
            tensor: Input tensor to reduce

        Returns:
            Tensor with sum across all workers
        """
        if not dist.is_initialized():
            return tensor

        result = tensor.clone()
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
        return result

    @staticmethod
    def all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
        """
        All-reduce tensor and compute mean across all workers.

        Args:
            tensor: Input tensor to reduce

        Returns:
            Tensor with mean across all workers
        """
        if not dist.is_initialized():
            return tensor

        result = tensor.clone()
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
        result /= dist.get_world_size()
        return result

    @staticmethod
    def broadcast(tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """
        Broadcast tensor from source rank to all workers.

        Args:
            tensor: Tensor to broadcast
            src: Source rank

        Returns:
            Broadcasted tensor
        """
        if not dist.is_initialized():
            return tensor

        result = tensor.clone()
        dist.broadcast(result, src=src)
        return result

    @staticmethod
    def all_gather(tensor: torch.Tensor) -> List[torch.Tensor]:
        """
        Gather tensors from all workers.

        Args:
            tensor: Local tensor

        Returns:
            List of tensors from all workers
        """
        if not dist.is_initialized():
            return [tensor]

        world_size = dist.get_world_size()
        tensor_list = [torch.zeros_like(tensor) for _ in range(world_size)]
        dist.all_gather(tensor_list, tensor)
        return tensor_list

    @staticmethod
    def barrier():
        """
        Synchronization barrier across all workers.
        Blocks until all workers reach this point.
        """
        if not dist.is_initialized():
            return

        dist.barrier()

    @staticmethod
    def reduce_scatter(tensors: List[torch.Tensor]) -> torch.Tensor:
        """
        Reduce-scatter operation.

        Args:
            tensors: List of tensors to scatter

        Returns:
            Reduced and scattered tensor for this rank
        """
        if not dist.is_initialized():
            return tensors[0] if tensors else torch.tensor([])

        output = torch.zeros_like(tensors[0])
        dist.reduce_scatter(output, tensors, op=dist.ReduceOp.SUM)
        return output

    @staticmethod
    def gather(
        tensor: torch.Tensor,
        dst: int = 0,
        gather_list: Optional[List[torch.Tensor]] = None
    ) -> Optional[List[torch.Tensor]]:
        """
        Gather tensors to destination rank.

        Args:
            tensor: Local tensor to gather
            dst: Destination rank
            gather_list: Pre-allocated list for gathering (only on dst rank)

        Returns:
            List of gathered tensors (only on dst rank)
        """
        if not dist.is_initialized():
            return [tensor]

        rank = dist.get_rank()
        world_size = dist.get_world_size()

        if rank == dst:
            if gather_list is None:
                gather_list = [torch.zeros_like(tensor) for _ in range(world_size)]
            dist.gather(tensor, gather_list=gather_list, dst=dst)
            return gather_list
        else:
            dist.gather(tensor, dst=dst)
            return None

    @staticmethod
    def scatter(
        tensor: torch.Tensor,
        scatter_list: Optional[List[torch.Tensor]] = None,
        src: int = 0
    ) -> torch.Tensor:
        """
        Scatter tensors from source rank.

        Args:
            tensor: Output tensor for this rank
            scatter_list: List of tensors to scatter (only on src rank)
            src: Source rank

        Returns:
            Scattered tensor for this rank
        """
        if not dist.is_initialized():
            return scatter_list[0] if scatter_list else tensor

        dist.scatter(tensor, scatter_list=scatter_list, src=src)
        return tensor

    @staticmethod
    def all_reduce_dict(
        metrics: dict,
        op: str = 'mean'
    ) -> dict:
        """
        All-reduce a dictionary of metrics.

        Args:
            metrics: Dictionary of metric name -> value
            op: Reduction operation ('sum' or 'mean')

        Returns:
            Dictionary with reduced metrics
        """
        if not dist.is_initialized():
            return metrics

        result = {}
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                tensor = torch.tensor([value], dtype=torch.float32)
            elif isinstance(value, torch.Tensor):
                tensor = value.clone().float()
            else:
                result[key] = value
                continue

            if op == 'sum':
                tensor = CommunicationUtils.all_reduce_sum(tensor)
            else:
                tensor = CommunicationUtils.all_reduce_mean(tensor)

            result[key] = tensor.item()

        return result

    @staticmethod
    def sync_grads(model: torch.nn.Module):
        """
        Synchronize gradients across all workers.

        Args:
            model: Model with gradients to sync
        """
        if not dist.is_initialized():
            return

        world_size = dist.get_world_size()
        for param in model.parameters():
            if param.grad is not None:
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                param.grad /= world_size

    @staticmethod
    def get_rank() -> int:
        """Get current process rank."""
        if not dist.is_initialized():
            return 0
        return dist.get_rank()

    @staticmethod
    def get_world_size() -> int:
        """Get total number of processes."""
        if not dist.is_initialized():
            return 1
        return dist.get_world_size()

    @staticmethod
    def is_main_process() -> bool:
        """Check if this is the main process (rank 0)."""
        return CommunicationUtils.get_rank() == 0

    @staticmethod
    def broadcast_object(obj, src: int = 0):
        """
        Broadcast arbitrary Python object.

        Args:
            obj: Object to broadcast
            src: Source rank

        Returns:
            Broadcasted object
        """
        if not dist.is_initialized():
            return obj

        object_list = [obj]
        dist.broadcast_object_list(object_list, src=src)
        return object_list[0]

    @staticmethod
    def all_gather_object(obj) -> list:
        """
        Gather arbitrary Python objects from all workers.

        Args:
            obj: Local object

        Returns:
            List of objects from all workers
        """
        if not dist.is_initialized():
            return [obj]

        world_size = dist.get_world_size()
        object_list = [None] * world_size
        dist.all_gather_object(object_list, obj)
        return object_list
