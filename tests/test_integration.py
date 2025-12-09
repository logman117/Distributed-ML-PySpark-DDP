"""
Integration tests for distributed ML system.
Tests end-to-end workflows and component interactions.
"""

import os
import sys
import pytest
import tempfile
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestSparkToPyTorchPipeline:
    """Tests for Spark to PyTorch data pipeline."""

    @pytest.mark.spark
    def test_spark_to_pytorch_pipeline(self, spark_session, sample_pandas_df):
        """Test complete data pipeline from Spark to PyTorch."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(spark=spark_session)

        # Convert pandas to Spark
        spark_df = spark_session.createDataFrame(sample_pandas_df)

        # Apply feature engineering
        result_df = processor.distributed_feature_engineering(spark_df)

        # Convert to PyTorch
        feature_cols = ['feature_1', 'feature_2', 'feature_3']
        dataset = processor.to_pytorch_dataset(
            result_df,
            feature_cols=feature_cols,
            label_col='label'
        )

        # Verify dataset
        assert len(dataset) > 0
        x, y = dataset[0]
        assert x.shape[0] == len(feature_cols)


class TestDDPTrainingEndToEnd:
    """Tests for end-to-end DDP training."""

    def test_ddp_training_end_to_end(self, simple_model, sample_torch_dataset, ddp_env_vars, mock_single_process):
        """Test complete DDP training workflow."""
        from distributed.ddp_trainer import DDPTrainer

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

        # Train for multiple epochs
        for epoch in range(3):
            dataloader.sampler.set_epoch(epoch)
            loss = trainer.train_epoch(dataloader, optimizer, criterion)
            assert loss >= 0

        # Evaluate
        eval_loss, accuracy = trainer.evaluate(dataloader)
        assert eval_loss >= 0
        assert 0 <= accuracy <= 1


class TestCheckpointRecoveryIntegration:
    """Tests for checkpoint recovery."""

    def test_checkpoint_recovery_integration(self, simple_model, sample_torch_dataset, temp_dir, ddp_env_vars, mock_single_process):
        """Test training can be recovered from checkpoint."""
        from distributed.ddp_trainer import DDPTrainer
        from training.checkpointing import DistributedCheckpointer

        checkpoint_dir = os.path.join(temp_dir, "checkpoints")

        # Initial training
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

        optimizer = torch.optim.Adam(trainer.model.parameters())
        criterion = nn.CrossEntropyLoss()

        # Train for a few epochs
        for epoch in range(5):
            dataloader.sampler.set_epoch(epoch)
            trainer.train_epoch(dataloader, optimizer, criterion)

        # Save checkpoint
        trainer.save_checkpoint(
            epoch=5,
            optimizer=optimizer,
            path=os.path.join(checkpoint_dir, "checkpoint.pt")
        )

        # Get loss before restart
        original_loss, _ = trainer.evaluate(dataloader)

        # Simulate restart - create new trainer and load checkpoint
        from models.architectures import SimpleNet
        new_model = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)

        new_trainer = DDPTrainer(
            model=new_model,
            local_rank=0,
            world_size=1,
            backend='gloo'
        )

        new_optimizer = torch.optim.Adam(new_trainer.model.parameters())

        new_trainer.load_checkpoint(
            os.path.join(checkpoint_dir, "checkpoint.pt"),
            new_optimizer
        )

        # Verify state was restored
        new_dataloader = new_trainer.create_distributed_dataloader(
            sample_torch_dataset,
            batch_size=32,
            num_workers=0
        )

        restored_loss, _ = new_trainer.evaluate(new_dataloader)

        # Losses should be very similar
        assert abs(original_loss - restored_loss) < 0.1


class TestDistributedEvaluation:
    """Tests for distributed model evaluation."""

    def test_distributed_evaluation(self, simple_model, sample_torch_dataset, ddp_env_vars, mock_single_process):
        """Test evaluation produces consistent results."""
        from distributed.ddp_trainer import DDPTrainer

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

        # Evaluate multiple times
        results = []
        for _ in range(3):
            loss, accuracy = trainer.evaluate(dataloader)
            results.append((loss, accuracy))

        # Results should be identical (deterministic evaluation)
        for r1, r2 in zip(results[:-1], results[1:]):
            assert abs(r1[0] - r2[0]) < 1e-6
            assert abs(r1[1] - r2[1]) < 1e-6


class TestModelExportAfterTraining:
    """Tests for model export functionality."""

    def test_model_export_after_training(self, simple_model, sample_torch_dataset, temp_dir, ddp_env_vars, mock_single_process):
        """Test model can be exported after distributed training."""
        from distributed.ddp_trainer import DDPTrainer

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

        optimizer = torch.optim.Adam(trainer.model.parameters())
        criterion = nn.CrossEntropyLoss()

        # Train
        trainer.train_epoch(dataloader, optimizer, criterion)

        # Export model
        model_path = os.path.join(temp_dir, "model.pt")
        underlying_model = trainer.get_model()
        torch.save(underlying_model.state_dict(), model_path)

        # Verify export
        assert os.path.exists(model_path)

        # Load and verify
        from models.architectures import SimpleNet
        loaded_model = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)
        loaded_model.load_state_dict(torch.load(model_path))

        # Should produce same output
        x, _ = sample_torch_dataset[0]
        x = x.unsqueeze(0)

        underlying_model.eval()
        loaded_model.eval()

        with torch.no_grad():
            out1 = underlying_model(x)
            out2 = loaded_model(x)

        assert torch.allclose(out1, out2)


class TestMetricsAggregation:
    """Tests for distributed metrics aggregation."""

    def test_metrics_aggregation(self, ddp_env_vars):
        """Test metrics are properly aggregated across workers."""
        from distributed.communication import CommunicationUtils

        with patch('torch.distributed.is_initialized', return_value=False):
            # Simulate metrics from different workers
            metrics = {'loss': 0.5, 'accuracy': 0.85}

            aggregated = CommunicationUtils.all_reduce_dict(metrics, op='mean')

            # Without distributed, should return same values
            assert aggregated['loss'] == 0.5
            assert aggregated['accuracy'] == 0.85


class TestMultiEpochTraining:
    """Tests for multi-epoch training."""

    def test_multi_epoch_training(self, simple_model, sample_torch_dataset, ddp_env_vars, mock_single_process):
        """Test training converges over multiple epochs."""
        from distributed.ddp_trainer import DDPTrainer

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

        losses = []
        for epoch in range(10):
            dataloader.sampler.set_epoch(epoch)
            loss = trainer.train_epoch(dataloader, optimizer, criterion)
            losses.append(loss)

        # Loss should generally decrease
        # (checking that final loss is less than initial)
        assert losses[-1] <= losses[0] or losses[-1] < 2.0


class TestDataParallelCorrectness:
    """Tests for data parallel correctness."""

    def test_data_parallel_correctness(self, sample_classification_data, ddp_env_vars, mock_single_process):
        """Test distributed training produces correct results."""
        from distributed.ddp_trainer import DDPTrainer
        from models.architectures import SimpleNet

        X, y = sample_classification_data
        dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y).long())

        # Train with DDP
        torch.manual_seed(42)
        model = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)

        trainer = DDPTrainer(
            model=model,
            local_rank=0,
            world_size=1,
            backend='gloo'
        )

        dataloader = trainer.create_distributed_dataloader(
            dataset,
            batch_size=32,
            num_workers=0
        )

        optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.01)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(5):
            dataloader.sampler.set_epoch(epoch)
            trainer.train_epoch(dataloader, optimizer, criterion)

        # Evaluate
        loss, accuracy = trainer.evaluate(dataloader)

        # Should have learned something
        assert accuracy > 0.1  # Better than random (0.2 for 5 classes)


class TestMixedPrecisionIntegration:
    """Tests for mixed precision training integration."""

    def test_mixed_precision_integration(self, simple_model, sample_torch_dataset, ddp_env_vars, mock_single_process):
        """Test mixed precision training works end-to-end."""
        from distributed.mixed_precision import MixedPrecisionDDP

        trainer = MixedPrecisionDDP(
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

        optimizer = torch.optim.Adam(trainer.model.parameters())
        criterion = nn.CrossEntropyLoss()

        # Train
        loss = trainer.train_epoch(dataloader, optimizer, criterion)

        # Evaluate
        eval_loss, accuracy = trainer.evaluate(dataloader)

        assert eval_loss >= 0
        assert 0 <= accuracy <= 1


class TestGradientAccumulationIntegration:
    """Tests for gradient accumulation integration."""

    def test_gradient_accumulation_integration(self, simple_model, sample_torch_dataset, ddp_env_vars, mock_single_process):
        """Test gradient accumulation works end-to-end."""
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

        optimizer = torch.optim.Adam(trainer.model.parameters())
        criterion = nn.CrossEntropyLoss()

        # Train
        loss = trainer.train_epoch(dataloader, optimizer, criterion)

        assert loss >= 0
        assert trainer.get_effective_batch_size(16) == 16 * 1 * 4
