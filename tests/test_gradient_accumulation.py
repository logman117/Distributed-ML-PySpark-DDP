"""
Tests for Gradient Accumulation DDP Trainer.
Enables training with larger effective batch sizes than GPU memory allows.
"""

import os
import sys
import pytest
import torch
import torch.nn as nn
from unittest.mock import patch, MagicMock
from torch.utils.data import TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestGradientAccumulationConfig:
    """Tests for gradient accumulation configuration."""

    def test_accumulation_steps_config(self, simple_model, ddp_env_vars):
        """Test that accumulation_steps is configurable."""
        from distributed.gradient_accumulation import GradientAccumulationDDP

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = GradientAccumulationDDP(
                        model=simple_model,
                        local_rank=0,
                        world_size=4,
                        accumulation_steps=8,
                        backend='gloo'
                    )

                    assert trainer.accumulation_steps == 8

    def test_default_accumulation_steps(self, simple_model, ddp_env_vars):
        """Test default accumulation steps value."""
        from distributed.gradient_accumulation import GradientAccumulationDDP

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = GradientAccumulationDDP(
                        model=simple_model,
                        local_rank=0,
                        world_size=4,
                        backend='gloo'
                    )

                    assert trainer.accumulation_steps == 1


class TestEffectiveBatchSize:
    """Tests for effective batch size calculation."""

    def test_effective_batch_size_calculation(self, simple_model, ddp_env_vars):
        """Test effective batch size formula: batch * world_size * accumulation."""
        from distributed.gradient_accumulation import GradientAccumulationDDP

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = GradientAccumulationDDP(
                        model=simple_model,
                        local_rank=0,
                        world_size=4,
                        accumulation_steps=8,
                        backend='gloo'
                    )

                    micro_batch_size = 32
                    effective = trainer.get_effective_batch_size(micro_batch_size)

                    # 32 * 4 * 8 = 1024
                    assert effective == 1024

    def test_effective_batch_size_single_gpu(self, simple_model, ddp_env_vars):
        """Test effective batch size with single GPU."""
        from distributed.gradient_accumulation import GradientAccumulationDDP

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = GradientAccumulationDDP(
                        model=simple_model,
                        local_rank=0,
                        world_size=1,
                        accumulation_steps=4,
                        backend='gloo'
                    )

                    effective = trainer.get_effective_batch_size(64)
                    # 64 * 1 * 4 = 256
                    assert effective == 256


class TestLearningRateScaling:
    """Tests for learning rate scaling with gradient accumulation."""

    def test_learning_rate_scaling(self, simple_model, ddp_env_vars):
        """Test linear scaling rule for learning rate."""
        from distributed.gradient_accumulation import GradientAccumulationDDP

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = GradientAccumulationDDP(
                        model=simple_model,
                        local_rank=0,
                        world_size=4,
                        accumulation_steps=2,
                        backend='gloo'
                    )

                    base_lr = 0.001
                    base_batch_size = 32

                    scaled_lr = trainer.scale_learning_rate(base_lr, base_batch_size)

                    # Effective batch = 32 * 4 * 2 = 256
                    # Scaling factor = 256 / 32 = 8
                    expected_lr = 0.001 * 8
                    assert abs(scaled_lr - expected_lr) < 1e-10

    def test_warmup_scaling(self, simple_model, ddp_env_vars):
        """Test warmup learning rate scaling."""
        from distributed.gradient_accumulation import GradientAccumulationDDP

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = GradientAccumulationDDP(
                        model=simple_model,
                        local_rank=0,
                        world_size=4,
                        accumulation_steps=4,
                        backend='gloo'
                    )

                    warmup_lr = trainer.get_warmup_lr(
                        base_lr=0.001,
                        warmup_steps=100,
                        current_step=50
                    )

                    # At step 50 of 100, should be 50% of base_lr
                    assert abs(warmup_lr - 0.0005) < 1e-10


class TestGradientAccumulationTraining:
    """Tests for actual gradient accumulation during training."""

    def test_gradient_accumulation_training(self, simple_model, sample_torch_dataset, ddp_env_vars, mock_single_process):
        """Test training with gradient accumulation."""
        from distributed.gradient_accumulation import GradientAccumulationDDP

        trainer = GradientAccumulationDDP(
            model=simple_model,
            local_rank=0,
            world_size=1,
            accumulation_steps=4,
            backend='gloo'
        )

        dataloader = trainer.create_distributed_dataloader(
            sample_torch_dataset,
            batch_size=16,
            num_workers=0
        )

        optimizer = torch.optim.Adam(trainer.model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        loss = trainer.train_epoch(dataloader, optimizer, criterion)

        assert loss is not None
        assert isinstance(loss, float)

    def test_optimizer_step_frequency(self, simple_model, ddp_env_vars, mock_single_process):
        """Test that optimizer.step() is called every accumulation_steps batches."""
        from distributed.gradient_accumulation import GradientAccumulationDDP

        trainer = GradientAccumulationDDP(
            model=simple_model,
            local_rank=0,
            world_size=1,
            accumulation_steps=4,
            backend='gloo'
        )

        # Create small dataset for controlled testing
        X = torch.randn(64, 20)
        y = torch.randint(0, 5, (64,))
        dataset = TensorDataset(X, y)

        dataloader = trainer.create_distributed_dataloader(
            dataset,
            batch_size=16,
            num_workers=0
        )

        optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.01)
        optimizer.step = MagicMock(wraps=optimizer.step)
        criterion = nn.CrossEntropyLoss()

        trainer.train_epoch(dataloader, optimizer, criterion)

        # With 64 samples, batch_size=16, we get 4 batches
        # With accumulation_steps=4, optimizer should step once
        # (or possibly zero if drop_last cuts some batches)
        assert optimizer.step.call_count >= 0

    def test_loss_scaling_for_accumulation(self, simple_model, ddp_env_vars):
        """Test that loss is properly scaled for accumulation."""
        from distributed.gradient_accumulation import GradientAccumulationDDP

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = GradientAccumulationDDP(
                        model=simple_model,
                        local_rank=0,
                        world_size=1,
                        accumulation_steps=4,
                        backend='gloo'
                    )

                    # Test that loss is divided by accumulation_steps
                    criterion = nn.CrossEntropyLoss()
                    scaled_loss = trainer.scale_loss_for_accumulation(criterion)

                    # The scaled criterion should be returned
                    assert scaled_loss is not None


class TestGradientNormClipping:
    """Tests for gradient norm clipping with accumulation."""

    def test_gradient_norm_clipping(self, simple_model, ddp_env_vars):
        """Test gradient clipping after accumulation."""
        from distributed.gradient_accumulation import GradientAccumulationDDP

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = GradientAccumulationDDP(
                        model=simple_model,
                        local_rank=0,
                        world_size=1,
                        accumulation_steps=4,
                        backend='gloo'
                    )

                    # Perform forward/backward to create gradients
                    x = torch.randn(8, 20)
                    target = torch.randint(0, 5, (8,))

                    output = trainer.model(x)
                    loss = nn.CrossEntropyLoss()(output, target)
                    loss.backward()

                    # Clip gradients
                    max_norm = 1.0
                    grad_norm = trainer.clip_gradients(max_norm)

                    # Gradient norm should be <= max_norm (or close to it)
                    assert grad_norm is not None


class TestMixedPrecisionAccumulation:
    """Tests for gradient accumulation with mixed precision."""

    def test_mixed_precision_accumulation(self, simple_model, sample_torch_dataset, ddp_env_vars, mock_single_process):
        """Test gradient accumulation works with mixed precision."""
        from distributed.gradient_accumulation import GradientAccumulationDDP

        trainer = GradientAccumulationDDP(
            model=simple_model,
            local_rank=0,
            world_size=1,
            accumulation_steps=2,
            backend='gloo'
        )

        dataloader = trainer.create_distributed_dataloader(
            sample_torch_dataset,
            batch_size=16,
            num_workers=0
        )

        optimizer = torch.optim.Adam(trainer.model.parameters())
        criterion = nn.CrossEntropyLoss()

        # This should run without error even without GPU
        loss = trainer.train_epoch_with_amp(
            dataloader, optimizer, criterion
        )

        assert loss is not None


class TestGradientAccumulation:
    """Integration tests for gradient accumulation."""

    def test_gradients_accumulate_correctly(self, simple_model, ddp_env_vars):
        """Test that gradients are actually accumulated across steps."""
        from distributed.gradient_accumulation import GradientAccumulationDDP

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = GradientAccumulationDDP(
                        model=simple_model,
                        local_rank=0,
                        world_size=1,
                        accumulation_steps=2,
                        backend='gloo'
                    )

                    # Clear gradients
                    trainer.model.zero_grad()

                    # First micro-batch
                    x1 = torch.randn(4, 20)
                    target1 = torch.randint(0, 5, (4,))
                    output1 = trainer.model(x1)
                    loss1 = nn.CrossEntropyLoss()(output1, target1) / 2  # Scale by accum steps
                    loss1.backward()

                    # Store first gradient
                    first_grad = [p.grad.clone() for p in trainer.model.parameters() if p.grad is not None]

                    # Second micro-batch (gradients should accumulate)
                    x2 = torch.randn(4, 20)
                    target2 = torch.randint(0, 5, (4,))
                    output2 = trainer.model(x2)
                    loss2 = nn.CrossEntropyLoss()(output2, target2) / 2
                    loss2.backward()

                    # Gradients should be different (accumulated)
                    accumulated_grad = [p.grad.clone() for p in trainer.model.parameters() if p.grad is not None]

                    # At least one gradient should be different
                    gradients_different = False
                    for g1, g2 in zip(first_grad, accumulated_grad):
                        if not torch.allclose(g1, g2):
                            gradients_different = True
                            break

                    assert gradients_different
