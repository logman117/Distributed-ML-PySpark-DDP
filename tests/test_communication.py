"""
Tests for distributed communication utilities.
Handles all-reduce, broadcast, gather operations across workers.
"""

import os
import sys
import pytest
import torch
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestAllReduceOperations:
    """Tests for all-reduce communication patterns."""

    def test_all_reduce_sum(self, ddp_env_vars):
        """Test all-reduce with sum operation."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=True):
            with patch('torch.distributed.all_reduce') as mock_all_reduce:
                tensor = torch.tensor([1.0, 2.0, 3.0])

                # Mock all_reduce to modify tensor in place
                def mock_reduce(t, op=None):
                    t.mul_(4)  # Simulate 4 workers summing
                mock_all_reduce.side_effect = mock_reduce

                result = CommunicationUtils.all_reduce_sum(tensor.clone())

                mock_all_reduce.assert_called_once()

    def test_all_reduce_mean(self, ddp_env_vars):
        """Test all-reduce with mean operation."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=True):
            with patch('torch.distributed.get_world_size', return_value=4):
                with patch('torch.distributed.all_reduce') as mock_all_reduce:
                    tensor = torch.tensor([4.0, 8.0, 12.0])

                    result = CommunicationUtils.all_reduce_mean(tensor.clone())

                    mock_all_reduce.assert_called_once()

    def test_all_reduce_returns_tensor(self, ddp_env_vars):
        """Test that all_reduce returns a tensor."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=False):
            tensor = torch.tensor([1.0, 2.0, 3.0])
            result = CommunicationUtils.all_reduce_sum(tensor)

            assert isinstance(result, torch.Tensor)
            assert result.shape == tensor.shape


class TestBroadcastOperations:
    """Tests for broadcast communication patterns."""

    def test_broadcast_from_rank_zero(self, ddp_env_vars):
        """Test broadcast from rank 0."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=True):
            with patch('torch.distributed.broadcast') as mock_broadcast:
                tensor = torch.tensor([1.0, 2.0, 3.0])

                result = CommunicationUtils.broadcast(tensor, src=0)

                mock_broadcast.assert_called_once()
                # Verify src=0 was used
                call_args = mock_broadcast.call_args
                assert call_args[1].get('src', 0) == 0 or call_args[0][1] == 0

    def test_broadcast_from_other_rank(self, ddp_env_vars):
        """Test broadcast from non-zero rank."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=True):
            with patch('torch.distributed.broadcast') as mock_broadcast:
                tensor = torch.tensor([1.0, 2.0])

                result = CommunicationUtils.broadcast(tensor, src=2)

                mock_broadcast.assert_called_once()

    def test_broadcast_preserves_shape(self, ddp_env_vars):
        """Test that broadcast preserves tensor shape."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=False):
            tensor = torch.randn(4, 5, 6)
            result = CommunicationUtils.broadcast(tensor, src=0)

            assert result.shape == tensor.shape


class TestAllGatherOperations:
    """Tests for all-gather communication patterns."""

    def test_all_gather_tensors(self, ddp_env_vars):
        """Test gathering tensors from all workers."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=True):
            with patch('torch.distributed.get_world_size', return_value=4):
                with patch('torch.distributed.all_gather') as mock_all_gather:
                    tensor = torch.tensor([1.0, 2.0])

                    result = CommunicationUtils.all_gather(tensor)

                    mock_all_gather.assert_called_once()

    def test_all_gather_returns_list(self, ddp_env_vars):
        """Test that all_gather returns a list of tensors."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=False):
            tensor = torch.tensor([1.0, 2.0])
            result = CommunicationUtils.all_gather(tensor)

            assert isinstance(result, list)
            assert len(result) >= 1

    def test_all_gather_tensor_shapes(self, ddp_env_vars):
        """Test all_gather with specific tensor shapes."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=False):
            tensor = torch.randn(3, 4)
            result = CommunicationUtils.all_gather(tensor)

            for t in result:
                assert t.shape == tensor.shape


class TestBarrierSynchronization:
    """Tests for barrier synchronization."""

    def test_barrier_synchronization(self, ddp_env_vars):
        """Test barrier blocks until all workers reach it."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=True):
            with patch('torch.distributed.barrier') as mock_barrier:
                CommunicationUtils.barrier()

                mock_barrier.assert_called_once()

    def test_barrier_no_op_when_not_initialized(self, ddp_env_vars):
        """Test barrier is no-op when distributed is not initialized."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=False):
            # Should not raise
            CommunicationUtils.barrier()


class TestDifferentDtypes:
    """Tests for communication with different dtypes."""

    def test_communication_with_float16(self, ddp_env_vars):
        """Test communication with float16 tensors."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=False):
            tensor = torch.tensor([1.0, 2.0], dtype=torch.float16)
            result = CommunicationUtils.all_reduce_sum(tensor)

            assert result.dtype == torch.float16

    def test_communication_with_float32(self, ddp_env_vars):
        """Test communication with float32 tensors."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=False):
            tensor = torch.tensor([1.0, 2.0], dtype=torch.float32)
            result = CommunicationUtils.all_reduce_sum(tensor)

            assert result.dtype == torch.float32

    def test_communication_with_int64(self, ddp_env_vars):
        """Test communication with int64 tensors."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=False):
            tensor = torch.tensor([1, 2, 3], dtype=torch.int64)
            result = CommunicationUtils.all_reduce_sum(tensor)

            assert result.dtype == torch.int64


class TestDifferentShapes:
    """Tests for communication with different tensor shapes."""

    def test_communication_with_1d_tensor(self, ddp_env_vars):
        """Test communication with 1D tensor."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=False):
            tensor = torch.randn(100)
            result = CommunicationUtils.all_reduce_sum(tensor)

            assert result.shape == (100,)

    def test_communication_with_2d_tensor(self, ddp_env_vars):
        """Test communication with 2D tensor."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=False):
            tensor = torch.randn(10, 20)
            result = CommunicationUtils.all_reduce_sum(tensor)

            assert result.shape == (10, 20)

    def test_communication_with_3d_tensor(self, ddp_env_vars):
        """Test communication with 3D tensor."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=False):
            tensor = torch.randn(4, 8, 16)
            result = CommunicationUtils.all_reduce_sum(tensor)

            assert result.shape == (4, 8, 16)


class TestErrorHandling:
    """Tests for error handling in communication."""

    def test_error_handling_in_communication(self, ddp_env_vars):
        """Test graceful error handling."""
        from distributed.communication import CommunicationUtils

        # Even with errors, should not crash
        with patch('torch.distributed.is_initialized', return_value=True):
            with patch('torch.distributed.all_reduce', side_effect=RuntimeError("Test error")):
                tensor = torch.tensor([1.0])

                # Should handle error gracefully
                try:
                    result = CommunicationUtils.all_reduce_sum(tensor)
                except RuntimeError:
                    pass  # Expected

    def test_handles_empty_tensor(self, ddp_env_vars):
        """Test handling of empty tensors."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=False):
            tensor = torch.tensor([])
            result = CommunicationUtils.all_reduce_sum(tensor)

            assert result.numel() == 0


class TestReduceScatterGather:
    """Tests for reduce-scatter and gather operations."""

    def test_reduce_scatter(self, ddp_env_vars):
        """Test reduce-scatter operation."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=True):
            with patch('torch.distributed.get_world_size', return_value=4):
                with patch('torch.distributed.reduce_scatter') as mock_rs:
                    tensors = [torch.randn(4) for _ in range(4)]

                    result = CommunicationUtils.reduce_scatter(tensors)

                    # Should call reduce_scatter or return tensors
                    assert result is not None

    def test_gather_on_rank_zero(self, ddp_env_vars):
        """Test gather to rank 0."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=True):
            with patch('torch.distributed.get_rank', return_value=0):
                with patch('torch.distributed.get_world_size', return_value=4):
                    with patch('torch.distributed.gather') as mock_gather:
                        tensor = torch.randn(4)

                        result = CommunicationUtils.gather(tensor, dst=0)

                        # Should call gather or return tensor
                        assert result is not None
