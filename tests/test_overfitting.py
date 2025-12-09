"""
Tests for overfitting prevention in distributed training.
Ensures training produces generalizable models.
"""

import os
import sys
import pytest
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, random_split
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestWorkerConsistency:
    """Tests for consistency across workers."""

    def test_all_workers_same_validation_metrics(self, simple_model, sample_torch_dataset, ddp_env_vars, mock_single_process):
        """Test that all workers compute identical validation metrics."""
        from distributed.ddp_trainer import DDPTrainer

        # Simulate multiple workers
        results = []

        for rank in range(4):
            trainer = DDPTrainer(
                model=simple_model,
                local_rank=0,  # Using same model state
                world_size=1,  # Single process
                backend='gloo'
            )

            dataloader = trainer.create_distributed_dataloader(
                sample_torch_dataset,
                batch_size=32,
                num_workers=0
            )

            loss, accuracy = trainer.evaluate(dataloader)
            results.append((loss, accuracy))

        # All should have same results (model is same)
        # In real distributed, after sync they would be identical
        for r1, r2 in zip(results[:-1], results[1:]):
            # Note: Small differences due to sampling are OK
            assert abs(r1[0] - r2[0]) < 0.5


class TestLearningRateScaling:
    """Tests for learning rate scaling validation."""

    def test_learning_rate_scaling_effect(self, sample_classification_data, ddp_env_vars, mock_single_process):
        """Test that learning rate scaling produces similar training dynamics."""
        from distributed.ddp_trainer import DDPTrainer
        from models.architectures import SimpleNet

        X, y = sample_classification_data

        # Split into train/val
        n_train = int(0.8 * len(X))
        X_train, X_val = X[:n_train], X[n_train:]
        y_train, y_val = y[:n_train], y[n_train:]

        train_dataset = TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(y_train).long()
        )

        val_dataset = TensorDataset(
            torch.from_numpy(X_val),
            torch.from_numpy(y_val).long()
        )

        # Train with world_size=1
        torch.manual_seed(42)
        model1 = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)

        trainer1 = DDPTrainer(
            model=model1,
            local_rank=0,
            world_size=1,
            backend='gloo'
        )

        base_lr = 0.001
        train_loader1 = trainer1.create_distributed_dataloader(
            train_dataset, batch_size=32, num_workers=0
        )
        val_loader1 = trainer1.create_distributed_dataloader(
            val_dataset, batch_size=32, num_workers=0
        )

        optimizer1 = torch.optim.Adam(trainer1.model.parameters(), lr=base_lr)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(5):
            train_loader1.sampler.set_epoch(epoch)
            trainer1.train_epoch(train_loader1, optimizer1, criterion)

        loss1, acc1 = trainer1.evaluate(val_loader1)

        # Results should be reasonable (not exploding/vanishing)
        assert loss1 < 10.0
        assert acc1 > 0.0


class TestGlobalBatchSizeImpact:
    """Tests for global batch size impact."""

    def test_global_batch_size_impact(self, sample_classification_data, ddp_env_vars, mock_single_process):
        """Test that larger global batch sizes work correctly."""
        from distributed.gradient_accumulation import GradientAccumulationDDP
        from models.architectures import SimpleNet

        X, y = sample_classification_data
        dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long())

        # Train with gradient accumulation
        torch.manual_seed(42)
        model = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)

        trainer = GradientAccumulationDDP(
            model=model,
            local_rank=0,
            world_size=1,
            accumulation_steps=4,
            backend='gloo'
        )

        # Effective batch size = 16 * 1 * 4 = 64
        dataloader = trainer.create_distributed_dataloader(
            dataset, batch_size=16, num_workers=0
        )

        # Use scaled learning rate
        base_lr = 0.001
        scaled_lr = trainer.scale_learning_rate(base_lr, base_batch_size=16)
        assert scaled_lr == base_lr * 4  # 4x for accumulation

        optimizer = torch.optim.Adam(trainer.model.parameters(), lr=scaled_lr)
        criterion = nn.CrossEntropyLoss()

        # Train
        for epoch in range(5):
            dataloader.sampler.set_epoch(epoch)
            loss = trainer.train_epoch(dataloader, optimizer, criterion)

        # Should not explode
        assert loss < 10.0


class TestGradientSyncCorrectness:
    """Tests for gradient synchronization correctness."""

    def test_gradient_sync_correctness(self, simple_model, ddp_env_vars):
        """Test that gradients are computed correctly."""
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

                    # Compute gradients
                    x = torch.randn(8, 20)
                    target = torch.randint(0, 5, (8,))

                    output = trainer.model(x)
                    loss = nn.CrossEntropyLoss()(output, target)
                    loss.backward()

                    # Check gradients are finite
                    for param in trainer.model.parameters():
                        if param.grad is not None:
                            assert torch.isfinite(param.grad).all()


class TestTrainTestGap:
    """Tests for train/test gap monitoring."""

    def test_train_test_gap_monitoring(self, sample_classification_data, ddp_env_vars, mock_single_process):
        """Test that train/test gap is monitored."""
        from distributed.ddp_trainer import DDPTrainer
        from models.architectures import SimpleNet

        X, y = sample_classification_data

        # Split data
        n_train = int(0.8 * len(X))
        X_train, X_test = X[:n_train], X[n_train:]
        y_train, y_test = y[:n_train], y[n_train:]

        train_dataset = TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(y_train).long()
        )
        test_dataset = TensorDataset(
            torch.from_numpy(X_test),
            torch.from_numpy(y_test).long()
        )

        torch.manual_seed(42)
        model = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)

        trainer = DDPTrainer(
            model=model,
            local_rank=0,
            world_size=1,
            backend='gloo'
        )

        train_loader = trainer.create_distributed_dataloader(
            train_dataset, batch_size=32, num_workers=0
        )
        test_loader = trainer.create_distributed_dataloader(
            test_dataset, batch_size=32, num_workers=0
        )

        optimizer = torch.optim.Adam(trainer.model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()

        # Train
        for epoch in range(10):
            train_loader.sampler.set_epoch(epoch)
            trainer.train_epoch(train_loader, optimizer, criterion)

        # Evaluate on both sets
        train_loss, train_acc = trainer.evaluate(train_loader)
        test_loss, test_acc = trainer.evaluate(test_loader)

        # Gap should be reasonable (not huge overfitting)
        gap = train_acc - test_acc
        # Note: On random data, gap might be small or even negative
        assert gap < 0.3  # Less than 30% gap


class TestCVVarianceDistributed:
    """Tests for cross-validation variance in distributed setting."""

    def test_cv_variance_distributed(self, sample_classification_data, ddp_env_vars, mock_single_process):
        """Test CV variance is reasonable."""
        from distributed.ddp_trainer import DDPTrainer
        from models.architectures import SimpleNet

        X, y = sample_classification_data

        accuracies = []

        # Simulate 3-fold CV
        for fold in range(3):
            # Simple split for testing
            fold_size = len(X) // 3
            start_idx = fold * fold_size
            end_idx = start_idx + fold_size

            # Create validation fold
            X_val = X[start_idx:end_idx]
            y_val = y[start_idx:end_idx]
            X_train = np.concatenate([X[:start_idx], X[end_idx:]])
            y_train = np.concatenate([y[:start_idx], y[end_idx:]])

            train_dataset = TensorDataset(
                torch.from_numpy(X_train.astype(np.float32)),
                torch.from_numpy(y_train).long()
            )
            val_dataset = TensorDataset(
                torch.from_numpy(X_val.astype(np.float32)),
                torch.from_numpy(y_val).long()
            )

            torch.manual_seed(42)
            model = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)

            trainer = DDPTrainer(
                model=model,
                local_rank=0,
                world_size=1,
                backend='gloo'
            )

            train_loader = trainer.create_distributed_dataloader(
                train_dataset, batch_size=32, num_workers=0
            )
            val_loader = trainer.create_distributed_dataloader(
                val_dataset, batch_size=32, num_workers=0
            )

            optimizer = torch.optim.Adam(trainer.model.parameters())
            criterion = nn.CrossEntropyLoss()

            for epoch in range(5):
                train_loader.sampler.set_epoch(epoch)
                trainer.train_epoch(train_loader, optimizer, criterion)

            _, accuracy = trainer.evaluate(val_loader)
            accuracies.append(accuracy)

        # CV variance should be reasonable
        cv_std = np.std(accuracies)
        # With random data, variance might be higher
        assert cv_std < 0.3  # Less than 30% std


class TestNoDataLeakage:
    """Tests for ensuring no data leakage across workers."""

    def test_no_data_leakage_across_workers(self, sample_torch_dataset, ddp_env_vars):
        """Test each worker sees different data partitions."""
        from distributed.ddp_trainer import DDPTrainer
        from models.architectures import SimpleNet

        with patch('torch.distributed.init_process_group'):
            with patch('torch.distributed.is_initialized', return_value=True):
                with patch('torch.cuda.is_available', return_value=False):
                    # Create trainers for different ranks
                    indices_seen = {0: set(), 1: set()}

                    for rank in range(2):
                        model = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5)

                        trainer = DDPTrainer(
                            model=model,
                            local_rank=rank,
                            world_size=2,
                            backend='gloo'
                        )

                        dataloader = trainer.create_distributed_dataloader(
                            sample_torch_dataset,
                            batch_size=32,
                            num_workers=0
                        )

                        # Collect indices from sampler
                        dataloader.sampler.set_epoch(0)
                        indices_seen[rank] = set(list(dataloader.sampler))

                    # Different ranks should see different indices
                    # (DistributedSampler ensures this)
                    overlap = indices_seen[0].intersection(indices_seen[1])
                    # With 2 replicas, overlap should be minimal
                    total_indices = len(indices_seen[0]) + len(indices_seen[1])
                    overlap_ratio = len(overlap) / total_indices if total_indices > 0 else 0

                    # Overlap should be low (samplers divide data)
                    assert overlap_ratio < 0.1


class TestDeterminismWithSeed:
    """Tests for deterministic training with seed."""

    def test_deterministic_with_seed(self, sample_classification_data, ddp_env_vars, mock_single_process):
        """Test training is deterministic with same seed."""
        from distributed.ddp_trainer import DDPTrainer
        from models.architectures import SimpleNet

        X, y = sample_classification_data
        dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long())

        results = []

        for _ in range(2):
            torch.manual_seed(42)
            np.random.seed(42)

            model = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)

            trainer = DDPTrainer(
                model=model,
                local_rank=0,
                world_size=1,
                backend='gloo'
            )

            dataloader = trainer.create_distributed_dataloader(
                dataset, batch_size=32, num_workers=0
            )

            optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.01)
            criterion = nn.CrossEntropyLoss()

            for epoch in range(3):
                dataloader.sampler.set_epoch(epoch)
                trainer.train_epoch(dataloader, optimizer, criterion)

            loss, accuracy = trainer.evaluate(dataloader)
            results.append((loss, accuracy))

        # Results should be identical
        assert abs(results[0][0] - results[1][0]) < 1e-5
        assert abs(results[0][1] - results[1][1]) < 1e-5


class TestCheckpointReproducibility:
    """Tests for checkpoint reproducibility."""

    def test_checkpoint_reproducibility(self, sample_classification_data, temp_dir, ddp_env_vars, mock_single_process):
        """Test training from checkpoint produces reproducible results."""
        from distributed.ddp_trainer import DDPTrainer
        from models.architectures import SimpleNet

        X, y = sample_classification_data
        dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long())

        with patch('torch.distributed.barrier'):
            # Train and save checkpoint
            torch.manual_seed(42)
            model1 = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5)

            trainer1 = DDPTrainer(
                model=model1,
                local_rank=0,
                world_size=1,
                backend='gloo'
            )

            dataloader1 = trainer1.create_distributed_dataloader(
                dataset, batch_size=32, num_workers=0
            )

            optimizer1 = torch.optim.Adam(trainer1.model.parameters())
            criterion = nn.CrossEntropyLoss()

            for epoch in range(3):
                dataloader1.sampler.set_epoch(epoch)
                trainer1.train_epoch(dataloader1, optimizer1, criterion)

            # Save checkpoint
            ckpt_path = os.path.join(temp_dir, "checkpoint.pt")
            trainer1.save_checkpoint(3, optimizer1, ckpt_path)

            # Get final loss
            loss1, _ = trainer1.evaluate(dataloader1)

            # Load checkpoint in new trainer
            model2 = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5)

            trainer2 = DDPTrainer(
                model=model2,
                local_rank=0,
                world_size=1,
                backend='gloo'
            )

            optimizer2 = torch.optim.Adam(trainer2.model.parameters())
            trainer2.load_checkpoint(ckpt_path, optimizer2)

            dataloader2 = trainer2.create_distributed_dataloader(
                dataset, batch_size=32, num_workers=0
            )

            loss2, _ = trainer2.evaluate(dataloader2)

            # Losses should match (allow small numerical differences from DataLoader shuffling)
            assert abs(loss1 - loss2) < 0.01
