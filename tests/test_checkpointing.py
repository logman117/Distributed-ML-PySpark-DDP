"""
Tests for fault-tolerant distributed checkpointing.
Handles save/load with proper synchronization across workers.
"""

import os
import sys
import pytest
import torch
import torch.nn as nn
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestCheckpointDirectoryCreation:
    """Tests for checkpoint directory management."""

    def test_checkpoint_directory_creation(self, temp_dir):
        """Test checkpoint directory is created."""
        from training.checkpointing import DistributedCheckpointer

        ckpt_dir = os.path.join(temp_dir, "new_checkpoints")
        checkpointer = DistributedCheckpointer(checkpoint_dir=ckpt_dir)

        assert os.path.exists(ckpt_dir)

    def test_nested_directory_creation(self, temp_dir):
        """Test nested directory creation."""
        from training.checkpointing import DistributedCheckpointer

        ckpt_dir = os.path.join(temp_dir, "nested", "checkpoints")
        checkpointer = DistributedCheckpointer(checkpoint_dir=ckpt_dir)

        assert os.path.exists(ckpt_dir)


class TestCheckpointSaving:
    """Tests for checkpoint saving."""

    def test_save_checkpoint_content(self, simple_model, checkpoint_dir):
        """Test checkpoint contains all required fields."""
        from training.checkpointing import DistributedCheckpointer

        checkpointer = DistributedCheckpointer(checkpoint_dir=checkpoint_dir)
        optimizer = torch.optim.Adam(simple_model.parameters())

        with patch('torch.distributed.is_initialized', return_value=False):
            checkpointer.save(
                epoch=10,
                model=simple_model,
                optimizer=optimizer,
                scheduler=None,
                metrics={'loss': 0.5, 'accuracy': 0.85},
                rank=0
            )

        # Find the saved checkpoint
        ckpt_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
        assert len(ckpt_files) > 0

        # Load and verify
        ckpt_path = os.path.join(checkpoint_dir, ckpt_files[0])
        checkpoint = torch.load(ckpt_path)

        assert 'epoch' in checkpoint
        assert 'model_state_dict' in checkpoint
        assert 'optimizer_state_dict' in checkpoint
        assert checkpoint['epoch'] == 10

    def test_save_checkpoint_rank_zero_only(self, simple_model, checkpoint_dir):
        """Test only rank 0 saves checkpoints."""
        from training.checkpointing import DistributedCheckpointer

        checkpointer = DistributedCheckpointer(checkpoint_dir=checkpoint_dir)
        optimizer = torch.optim.Adam(simple_model.parameters())

        # Save from rank 1 - should not create file
        with patch('torch.distributed.is_initialized', return_value=False):
            checkpointer.save(
                epoch=5,
                model=simple_model,
                optimizer=optimizer,
                scheduler=None,
                metrics={},
                rank=1
            )

        # Count checkpoint files
        ckpt_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
        assert len(ckpt_files) == 0


class TestCheckpointLoading:
    """Tests for checkpoint loading."""

    def test_load_checkpoint_restores_state(self, simple_model, checkpoint_dir):
        """Test loading checkpoint restores model state."""
        from training.checkpointing import DistributedCheckpointer
        from models.architectures import SimpleNet

        checkpointer = DistributedCheckpointer(checkpoint_dir=checkpoint_dir)
        optimizer = torch.optim.Adam(simple_model.parameters())

        # Modify model and save
        for param in simple_model.parameters():
            param.data.fill_(1.0)

        with patch('torch.distributed.is_initialized', return_value=False):
            checkpointer.save(
                epoch=5,
                model=simple_model,
                optimizer=optimizer,
                scheduler=None,
                metrics={},
                rank=0
            )

        # Create new model and optimizer
        new_model = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)
        new_optimizer = torch.optim.Adam(new_model.parameters())

        # Load checkpoint
        epoch = checkpointer.load_latest(
            model=new_model,
            optimizer=new_optimizer,
            scheduler=None,
            rank=0
        )

        assert epoch == 5

        # Verify parameters match
        for p1, p2 in zip(simple_model.parameters(), new_model.parameters()):
            assert torch.allclose(p1, p2)

    def test_latest_checkpoint_detection(self, simple_model, checkpoint_dir):
        """Test finding the latest checkpoint."""
        from training.checkpointing import DistributedCheckpointer

        checkpointer = DistributedCheckpointer(checkpoint_dir=checkpoint_dir)
        optimizer = torch.optim.Adam(simple_model.parameters())

        # Save multiple checkpoints
        with patch('torch.distributed.is_initialized', return_value=False):
            for epoch in [5, 10, 15]:
                checkpointer.save(
                    epoch=epoch,
                    model=simple_model,
                    optimizer=optimizer,
                    scheduler=None,
                    metrics={},
                    rank=0
                )

        latest_path = checkpointer.get_latest_checkpoint_path()
        assert latest_path is not None
        assert 'epoch_15' in latest_path or '15' in latest_path


class TestCheckpointFrequency:
    """Tests for checkpoint frequency."""

    def test_checkpoint_frequency(self, simple_model, checkpoint_dir):
        """Test checkpoints are saved at correct frequency."""
        from training.checkpointing import DistributedCheckpointer

        checkpointer = DistributedCheckpointer(
            checkpoint_dir=checkpoint_dir,
            save_freq=5
        )

        optimizer = torch.optim.Adam(simple_model.parameters())

        # Simulate multiple epochs
        with patch('torch.distributed.is_initialized', return_value=False):
            for epoch in range(1, 16):
                if checkpointer.should_save(epoch):
                    checkpointer.save(
                        epoch=epoch,
                        model=simple_model,
                        optimizer=optimizer,
                        scheduler=None,
                        metrics={},
                        rank=0
                    )

        # Should have saved at epochs 5, 10, 15
        ckpt_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
        assert len(ckpt_files) == 3


class TestCheckpointCleanup:
    """Tests for old checkpoint cleanup."""

    def test_max_checkpoints_cleanup(self, simple_model, checkpoint_dir):
        """Test old checkpoints are cleaned up."""
        from training.checkpointing import DistributedCheckpointer

        checkpointer = DistributedCheckpointer(
            checkpoint_dir=checkpoint_dir,
            max_checkpoints=3
        )

        optimizer = torch.optim.Adam(simple_model.parameters())

        # Save more checkpoints than max
        with patch('torch.distributed.is_initialized', return_value=False):
            for epoch in range(1, 7):
                checkpointer.save(
                    epoch=epoch,
                    model=simple_model,
                    optimizer=optimizer,
                    scheduler=None,
                    metrics={},
                    rank=0
                )

        # Should only have 3 checkpoints
        ckpt_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
        assert len(ckpt_files) <= 3


class TestCheckpointBroadcast:
    """Tests for checkpoint broadcasting to workers."""

    def test_checkpoint_broadcast_to_workers(self, simple_model, checkpoint_dir):
        """Test checkpoint is broadcasted to all workers."""
        from training.checkpointing import DistributedCheckpointer

        checkpointer = DistributedCheckpointer(checkpoint_dir=checkpoint_dir)
        optimizer = torch.optim.Adam(simple_model.parameters())

        # Save checkpoint
        with patch('torch.distributed.is_initialized', return_value=False):
            checkpointer.save(
                epoch=5,
                model=simple_model,
                optimizer=optimizer,
                scheduler=None,
                metrics={},
                rank=0
            )

        # Load on different rank
        from models.architectures import SimpleNet
        new_model = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)
        new_optimizer = torch.optim.Adam(new_model.parameters())

        with patch('torch.distributed.is_initialized', return_value=True):
            with patch('torch.distributed.barrier'):
                with patch('torch.distributed.broadcast'):
                    epoch = checkpointer.load_latest(
                        model=new_model,
                        optimizer=new_optimizer,
                        scheduler=None,
                        rank=1  # Non-zero rank
                    )

                    assert epoch == 5


class TestOptimizerSchedulerState:
    """Tests for optimizer and scheduler state restoration."""

    def test_optimizer_state_restoration(self, simple_model, checkpoint_dir):
        """Test optimizer state is restored correctly."""
        from training.checkpointing import DistributedCheckpointer

        checkpointer = DistributedCheckpointer(checkpoint_dir=checkpoint_dir)
        optimizer = torch.optim.Adam(simple_model.parameters(), lr=0.001)

        # Train a bit to create optimizer state
        x = torch.randn(8, 20)
        target = torch.randint(0, 5, (8,))

        for _ in range(5):
            optimizer.zero_grad()
            output = simple_model(x)
            loss = nn.CrossEntropyLoss()(output, target)
            loss.backward()
            optimizer.step()

        # Save checkpoint
        with patch('torch.distributed.is_initialized', return_value=False):
            checkpointer.save(
                epoch=5,
                model=simple_model,
                optimizer=optimizer,
                scheduler=None,
                metrics={},
                rank=0
            )

        # Create new optimizer and load
        from models.architectures import SimpleNet
        new_model = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)
        new_optimizer = torch.optim.Adam(new_model.parameters(), lr=0.001)

        checkpointer.load_latest(
            model=new_model,
            optimizer=new_optimizer,
            scheduler=None,
            rank=0
        )

        # Verify optimizer state was loaded
        assert len(new_optimizer.state) > 0

    def test_scheduler_state_restoration(self, simple_model, checkpoint_dir):
        """Test scheduler state is restored correctly."""
        from training.checkpointing import DistributedCheckpointer

        checkpointer = DistributedCheckpointer(checkpoint_dir=checkpoint_dir)
        optimizer = torch.optim.Adam(simple_model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5)

        # Step scheduler a few times
        for _ in range(10):
            scheduler.step()

        original_lr = scheduler.get_last_lr()[0]

        # Save checkpoint
        with patch('torch.distributed.is_initialized', return_value=False):
            checkpointer.save(
                epoch=10,
                model=simple_model,
                optimizer=optimizer,
                scheduler=scheduler,
                metrics={},
                rank=0
            )

        # Create new scheduler and load
        from models.architectures import SimpleNet
        new_model = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)
        new_optimizer = torch.optim.Adam(new_model.parameters(), lr=0.001)
        new_scheduler = torch.optim.lr_scheduler.StepLR(new_optimizer, step_size=5)

        checkpointer.load_latest(
            model=new_model,
            optimizer=new_optimizer,
            scheduler=new_scheduler,
            rank=0
        )

        # Verify scheduler state matches
        new_lr = new_scheduler.get_last_lr()[0]
        assert abs(original_lr - new_lr) < 1e-10


class TestResumeTraining:
    """Tests for resuming training from checkpoint."""

    def test_resume_training_from_checkpoint(self, simple_model, checkpoint_dir):
        """Test training can resume from checkpoint."""
        from training.checkpointing import DistributedCheckpointer

        checkpointer = DistributedCheckpointer(checkpoint_dir=checkpoint_dir)
        optimizer = torch.optim.Adam(simple_model.parameters())

        # Train and save
        x = torch.randn(8, 20)
        target = torch.randint(0, 5, (8,))

        for _ in range(5):
            optimizer.zero_grad()
            output = simple_model(x)
            loss = nn.CrossEntropyLoss()(output, target)
            loss.backward()
            optimizer.step()

        with patch('torch.distributed.is_initialized', return_value=False):
            checkpointer.save(
                epoch=5,
                model=simple_model,
                optimizer=optimizer,
                scheduler=None,
                metrics={'loss': 0.5},
                rank=0
            )

        # Load and continue training
        from models.architectures import SimpleNet
        new_model = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)
        new_optimizer = torch.optim.Adam(new_model.parameters())

        start_epoch = checkpointer.load_latest(
            model=new_model,
            optimizer=new_optimizer,
            scheduler=None,
            rank=0
        )

        # Continue training from start_epoch
        for epoch in range(start_epoch + 1, start_epoch + 6):
            optimizer.zero_grad()
            output = new_model(x)
            loss = nn.CrossEntropyLoss()(output, target)
            loss.backward()
            new_optimizer.step()

        # Verify we can still forward pass
        with torch.no_grad():
            output = new_model(x)
            assert output.shape == (8, 5)
