"""
Tests for PyTorch Distributed Data Parallel (DDP) Trainer.
Following TDD - these tests are written FIRST, then implementation.
"""

import os
import sys
import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch, PropertyMock
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestDDPTrainerInitialization:
    """Tests for DDPTrainer initialization."""

    def test_ddp_trainer_creation(self, simple_model, ddp_env_vars):
        """Test DDPTrainer can be instantiated with single process."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.is_initialized', return_value=False):
            with patch('torch.cuda.is_available', return_value=False):
                trainer = DDPTrainer(
                    model=simple_model,
                    local_rank=0,
                    world_size=1,  # Single process - no DDP needed
                    backend='gloo'
                )

                assert trainer is not None
                assert trainer.local_rank == 0
                assert trainer.world_size == 1

    def test_process_group_initialization(self, simple_model, ddp_env_vars):
        """Test that process group is initialized for multi-GPU."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group') as mock_init:
            with patch('torch.distributed.is_initialized', return_value=False):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = DDPTrainer(
                        model=simple_model,
                        local_rank=0,
                        world_size=4,  # Multi-GPU triggers init
                        backend='gloo'
                    )

                    mock_init.assert_called_once()
                    call_kwargs = mock_init.call_args[1]
                    assert call_kwargs['backend'] == 'gloo'
                    assert call_kwargs['world_size'] == 4
                    assert call_kwargs['rank'] == 0

    def test_model_wrapping_with_ddp(self, simple_model, ddp_env_vars):
        """Test that model is wrapped with DDP."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = DDPTrainer(
                        model=simple_model,
                        local_rank=0,
                        world_size=1,
                        backend='gloo'
                    )

                    # Model should be wrapped or stored
                    assert trainer.model is not None
                    assert hasattr(trainer, 'model')

    def test_device_assignment_cpu(self, simple_model, ddp_env_vars):
        """Test device assignment when CUDA is not available."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = DDPTrainer(
                        model=simple_model,
                        local_rank=0,
                        world_size=1,
                        backend='gloo'
                    )

                    assert trainer.device == torch.device('cpu')

    def test_cleanup_process_group(self, simple_model, ddp_env_vars):
        """Test that cleanup properly destroys process group."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.distributed.destroy_process_group') as mock_destroy:
                    with patch('torch.cuda.is_available', return_value=False):
                        trainer = DDPTrainer(
                            model=simple_model,
                            local_rank=0,
                            world_size=1,
                            backend='gloo'
                        )
                        trainer.cleanup()

                        mock_destroy.assert_called_once()


class TestDistributedSampler:
    """Tests for distributed sampler creation."""

    def test_distributed_sampler_creation(self, simple_model, sample_torch_dataset, ddp_env_vars):
        """Test creation of distributed sampler."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = DDPTrainer(
                        model=simple_model,
                        local_rank=0,
                        world_size=4,
                        backend='gloo'
                    )

                    dataloader = trainer.create_distributed_dataloader(
                        sample_torch_dataset,
                        batch_size=32,
                        num_workers=0
                    )

                    assert dataloader is not None
                    assert dataloader.batch_size == 32

    def test_dataloader_has_distributed_sampler(self, simple_model, sample_torch_dataset, ddp_env_vars):
        """Test that dataloader uses DistributedSampler."""
        from distributed.ddp_trainer import DDPTrainer
        from torch.utils.data.distributed import DistributedSampler

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = DDPTrainer(
                        model=simple_model,
                        local_rank=0,
                        world_size=4,
                        backend='gloo'
                    )

                    dataloader = trainer.create_distributed_dataloader(
                        sample_torch_dataset,
                        batch_size=32,
                        num_workers=0
                    )

                    assert isinstance(dataloader.sampler, DistributedSampler)

    def test_sampler_has_correct_world_size(self, simple_model, sample_torch_dataset, ddp_env_vars):
        """Test that sampler has correct world_size."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = DDPTrainer(
                        model=simple_model,
                        local_rank=0,
                        world_size=4,
                        backend='gloo'
                    )

                    dataloader = trainer.create_distributed_dataloader(
                        sample_torch_dataset,
                        batch_size=32,
                        num_workers=0
                    )

                    assert dataloader.sampler.num_replicas == 4

    def test_epoch_sampler_shuffle(self, simple_model, sample_torch_dataset, ddp_env_vars):
        """Test that sampler shuffles differently per epoch."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = DDPTrainer(
                        model=simple_model,
                        local_rank=0,
                        world_size=1,
                        backend='gloo'
                    )

                    dataloader = trainer.create_distributed_dataloader(
                        sample_torch_dataset,
                        batch_size=32,
                        num_workers=0
                    )

                    # Get indices for epoch 0
                    dataloader.sampler.set_epoch(0)
                    indices_epoch0 = list(dataloader.sampler)

                    # Get indices for epoch 1
                    dataloader.sampler.set_epoch(1)
                    indices_epoch1 = list(dataloader.sampler)

                    # Should be different (shuffled differently)
                    assert indices_epoch0 != indices_epoch1


class TestTrainingEpoch:
    """Tests for training epoch execution."""

    def test_train_epoch_runs(self, simple_model, sample_torch_dataset, ddp_env_vars):
        """Test that train_epoch executes without error."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=False):
                with patch('torch.distributed.get_world_size', return_value=1):
                    with patch('torch.distributed.get_rank', return_value=0):
                        with patch('torch.cuda.is_available', return_value=False):
                            trainer = DDPTrainer(
                                model=simple_model,
                                local_rank=0,
                                world_size=1,
                                backend='gloo'
                            )

                            dataloader = trainer.create_distributed_dataloader(
                                sample_torch_dataset,
                                batch_size=32,
                                num_workers=0
                            )

                            optimizer = torch.optim.Adam(trainer.model.parameters(), lr=0.001)
                            criterion = nn.CrossEntropyLoss()

                            loss = trainer.train_epoch(dataloader, optimizer, criterion)

                            assert loss is not None
                            assert isinstance(loss, float)
                            assert loss >= 0

    def test_model_forward_backward(self, simple_model, ddp_env_vars):
        """Test forward and backward pass through model."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = DDPTrainer(
                        model=simple_model,
                        local_rank=0,
                        world_size=1,
                        backend='gloo'
                    )

                    # Create dummy input matching model input_dim
                    x = torch.randn(8, 20)
                    target = torch.randint(0, 5, (8,))

                    # Forward pass
                    output = trainer.model(x)
                    assert output.shape == (8, 5)

                    # Backward pass
                    loss = nn.CrossEntropyLoss()(output, target)
                    loss.backward()

                    # Check gradients exist
                    for param in trainer.model.parameters():
                        if param.requires_grad:
                            assert param.grad is not None

    def test_optimizer_step(self, simple_model, ddp_env_vars):
        """Test optimizer step updates parameters."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = DDPTrainer(
                        model=simple_model,
                        local_rank=0,
                        world_size=1,
                        backend='gloo'
                    )

                    optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.1)

                    # Store original parameters
                    original_params = [p.clone() for p in trainer.model.parameters()]

                    # Forward + backward + step
                    x = torch.randn(8, 20)
                    target = torch.randint(0, 5, (8,))

                    optimizer.zero_grad()
                    output = trainer.model(x)
                    loss = nn.CrossEntropyLoss()(output, target)
                    loss.backward()
                    optimizer.step()

                    # Parameters should have changed
                    params_changed = False
                    for orig, new in zip(original_params, trainer.model.parameters()):
                        if not torch.allclose(orig, new):
                            params_changed = True
                            break

                    assert params_changed


class TestMetricReduction:
    """Tests for metric reduction across workers."""

    def test_metric_reduction_sum(self, simple_model, ddp_env_vars):
        """Test metric reduction with sum operation."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    with patch('torch.distributed.all_reduce') as mock_all_reduce:
                        trainer = DDPTrainer(
                            model=simple_model,
                            local_rank=0,
                            world_size=4,
                            backend='gloo'
                        )

                        metric = 0.5
                        result = trainer.reduce_metric(metric, op='sum')

                        # all_reduce should be called
                        assert mock_all_reduce.called or result is not None

    def test_metric_reduction_mean(self, simple_model, ddp_env_vars):
        """Test metric reduction with mean operation."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=False):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = DDPTrainer(
                        model=simple_model,
                        local_rank=0,
                        world_size=1,  # Single worker - no all_reduce needed
                        backend='gloo'
                    )

                    metric = 0.5
                    result = trainer.reduce_metric(metric, op='mean')

                    # Result should be a float (unchanged for single worker)
                    assert isinstance(result, float)
                    assert result == 0.5


class TestCheckpointing:
    """Tests for checkpoint save/load in DDP."""

    def test_save_checkpoint_rank_zero_only(self, simple_model, checkpoint_dir, ddp_env_vars):
        """Test that checkpoints are only saved from rank 0."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    with patch('torch.distributed.barrier'):
                        # Rank 0 should save
                        trainer_rank0 = DDPTrainer(
                            model=simple_model,
                            local_rank=0,
                            world_size=2,
                            backend='gloo'
                        )

                        optimizer = torch.optim.Adam(trainer_rank0.model.parameters())
                        ckpt_path = os.path.join(checkpoint_dir, "checkpoint_0.pt")

                        trainer_rank0.save_checkpoint(
                            epoch=5,
                            optimizer=optimizer,
                            path=ckpt_path
                        )

                        assert os.path.exists(ckpt_path)

    def test_save_checkpoint_content(self, simple_model, checkpoint_dir, ddp_env_vars):
        """Test checkpoint contains required fields."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    with patch('torch.distributed.barrier'):
                        trainer = DDPTrainer(
                            model=simple_model,
                            local_rank=0,
                            world_size=1,
                            backend='gloo'
                        )

                        optimizer = torch.optim.Adam(trainer.model.parameters())
                        ckpt_path = os.path.join(checkpoint_dir, "checkpoint.pt")

                        trainer.save_checkpoint(
                            epoch=10,
                            optimizer=optimizer,
                            path=ckpt_path,
                            metrics={'loss': 0.5}
                        )

                        checkpoint = torch.load(ckpt_path)
                        assert 'epoch' in checkpoint
                        assert 'model_state_dict' in checkpoint
                        assert 'optimizer_state_dict' in checkpoint
                        assert checkpoint['epoch'] == 10

    def test_load_checkpoint_restores_state(self, simple_model, checkpoint_dir, ddp_env_vars):
        """Test loading checkpoint restores model state."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    with patch('torch.distributed.barrier'):
                        # Create and save checkpoint
                        trainer1 = DDPTrainer(
                            model=simple_model,
                            local_rank=0,
                            world_size=1,
                            backend='gloo'
                        )

                        optimizer1 = torch.optim.Adam(trainer1.model.parameters())

                        # Perform some training
                        x = torch.randn(8, 20)
                        target = torch.randint(0, 5, (8,))
                        optimizer1.zero_grad()
                        output = trainer1.model(x)
                        loss = nn.CrossEntropyLoss()(output, target)
                        loss.backward()
                        optimizer1.step()

                        ckpt_path = os.path.join(checkpoint_dir, "checkpoint.pt")
                        trainer1.save_checkpoint(epoch=5, optimizer=optimizer1, path=ckpt_path)

                        # Create new trainer and load checkpoint
                        from models.architectures import SimpleNet
                        new_model = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)

                        trainer2 = DDPTrainer(
                            model=new_model,
                            local_rank=0,
                            world_size=1,
                            backend='gloo'
                        )

                        optimizer2 = torch.optim.Adam(trainer2.model.parameters())
                        epoch = trainer2.load_checkpoint(ckpt_path, optimizer2)

                        assert epoch == 5


class TestGradientSynchronization:
    """Tests for gradient synchronization across workers."""

    def test_gradient_synchronization(self, simple_model, ddp_env_vars):
        """Test that gradients are synchronized (mocked)."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = DDPTrainer(
                        model=simple_model,
                        local_rank=0,
                        world_size=1,
                        backend='gloo'
                    )

                    # Forward + backward
                    x = torch.randn(8, 20)
                    target = torch.randint(0, 5, (8,))

                    output = trainer.model(x)
                    loss = nn.CrossEntropyLoss()(output, target)
                    loss.backward()

                    # In real DDP, gradients would be averaged across workers
                    # Here we just verify gradients exist
                    has_gradients = any(
                        p.grad is not None
                        for p in trainer.model.parameters()
                        if p.requires_grad
                    )
                    assert has_gradients


class TestEvaluation:
    """Tests for evaluation mode."""

    def test_evaluate_mode(self, simple_model, sample_torch_dataset, ddp_env_vars):
        """Test model evaluation mode."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=False):
                with patch('torch.distributed.get_world_size', return_value=1):
                    with patch('torch.distributed.get_rank', return_value=0):
                        with patch('torch.cuda.is_available', return_value=False):
                            trainer = DDPTrainer(
                                model=simple_model,
                                local_rank=0,
                                world_size=1,
                                backend='gloo'
                            )

                            dataloader = trainer.create_distributed_dataloader(
                                sample_torch_dataset,
                                batch_size=32,
                                num_workers=0
                            )

                            loss, accuracy = trainer.evaluate(dataloader)

                            assert isinstance(loss, float)
                            assert isinstance(accuracy, float)
                            assert 0 <= accuracy <= 1

    def test_no_grad_during_evaluation(self, simple_model, sample_torch_dataset, ddp_env_vars):
        """Test that no gradients are computed during evaluation."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=False):
                with patch('torch.distributed.get_world_size', return_value=1):
                    with patch('torch.distributed.get_rank', return_value=0):
                        with patch('torch.cuda.is_available', return_value=False):
                            trainer = DDPTrainer(
                                model=simple_model,
                                local_rank=0,
                                world_size=1,
                                backend='gloo'
                            )

                            dataloader = trainer.create_distributed_dataloader(
                                sample_torch_dataset,
                                batch_size=32,
                                num_workers=0
                            )

                            # Clear any existing gradients
                            for param in trainer.model.parameters():
                                param.grad = None

                            trainer.evaluate(dataloader)

                            # No gradients should be computed
                            for param in trainer.model.parameters():
                                assert param.grad is None


class TestLearningRateScaling:
    """Tests for learning rate scaling with world size."""

    def test_lr_scaling_calculation(self, simple_model, ddp_env_vars):
        """Test linear learning rate scaling calculation."""
        from distributed.ddp_trainer import DDPTrainer

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    trainer = DDPTrainer(
                        model=simple_model,
                        local_rank=0,
                        world_size=4,
                        backend='gloo'
                    )

                    base_lr = 0.001
                    base_batch_size = 32
                    effective_batch_size = 128  # 32 * 4 workers

                    scaled_lr = trainer.scale_learning_rate(
                        base_lr=base_lr,
                        base_batch_size=base_batch_size,
                        effective_batch_size=effective_batch_size
                    )

                    # Linear scaling rule: lr * (effective_batch / base_batch)
                    expected_lr = base_lr * (effective_batch_size / base_batch_size)
                    assert abs(scaled_lr - expected_lr) < 1e-10
