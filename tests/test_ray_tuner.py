"""
Tests for Ray distributed hyperparameter tuning.
Uses Optuna-based Bayesian search with early stopping.
"""

import os
import sys
import pytest
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# Skip all tests if Ray is not available
ray = pytest.importorskip("ray")


class TestRayInitialization:
    """Tests for Ray initialization."""

    def test_ray_initialization(self):
        """Test Ray can be initialized."""
        from tuning.ray_tuner import DistributedHyperparameterTuner

        # Ensure Ray is shut down first
        if ray.is_initialized():
            ray.shutdown()

        tuner = DistributedHyperparameterTuner(
            num_gpus=0,
            num_cpus=2
        )

        assert ray.is_initialized()

        tuner.shutdown()

    def test_initialization_with_existing_ray(self):
        """Test tuner works with existing Ray session."""
        from tuning.ray_tuner import DistributedHyperparameterTuner

        if not ray.is_initialized():
            ray.init(num_cpus=2, num_gpus=0, include_dashboard=False)

        tuner = DistributedHyperparameterTuner(
            num_gpus=0,
            num_cpus=2,
            auto_init=False
        )

        assert ray.is_initialized()

        ray.shutdown()


class TestSearchSpaceDefinition:
    """Tests for hyperparameter search space."""

    def test_search_space_definition(self):
        """Test search space is properly defined."""
        from tuning.ray_tuner import DistributedHyperparameterTuner

        if ray.is_initialized():
            ray.shutdown()

        tuner = DistributedHyperparameterTuner(num_gpus=0, num_cpus=2)
        space = tuner.define_search_space()

        assert 'learning_rate' in space
        assert 'batch_size' in space
        assert 'hidden_dim' in space
        assert 'dropout' in space

        tuner.shutdown()

    def test_custom_search_space(self):
        """Test custom search space can be used."""
        from tuning.ray_tuner import DistributedHyperparameterTuner
        from ray import tune

        if ray.is_initialized():
            ray.shutdown()

        tuner = DistributedHyperparameterTuner(num_gpus=0, num_cpus=2)

        custom_space = {
            'custom_param': tune.uniform(0, 1),
            'another_param': tune.choice([1, 2, 3])
        }

        tuner.set_search_space(custom_space)

        assert tuner.search_space == custom_space

        tuner.shutdown()


class TestTrainingFunction:
    """Tests for training function execution."""

    def test_training_function_execution(self):
        """Test training function can be executed."""
        from tuning.ray_tuner import DistributedHyperparameterTuner

        if ray.is_initialized():
            ray.shutdown()

        tuner = DistributedHyperparameterTuner(num_gpus=0, num_cpus=2)

        # Test with simple config
        config = {
            'learning_rate': 0.001,
            'batch_size': 32,
            'hidden_dim': 64,
            'dropout': 0.1,
            'num_layers': 2
        }

        # The training function should be callable
        assert callable(tuner.training_function)

        tuner.shutdown()

    def test_training_function_reports_metrics(self):
        """Test training function reports metrics."""
        from tuning.ray_tuner import DistributedHyperparameterTuner

        if ray.is_initialized():
            ray.shutdown()

        tuner = DistributedHyperparameterTuner(num_gpus=0, num_cpus=2)

        # This would be tested in integration tests
        # Here we just verify the structure exists
        assert hasattr(tuner, 'training_function')

        tuner.shutdown()


class TestASHAScheduler:
    """Tests for ASHA scheduler configuration."""

    def test_asha_scheduler_config(self):
        """Test ASHA scheduler is configured correctly."""
        from tuning.ray_tuner import DistributedHyperparameterTuner

        if ray.is_initialized():
            ray.shutdown()

        tuner = DistributedHyperparameterTuner(num_gpus=0, num_cpus=2)

        scheduler = tuner.create_scheduler(
            max_epochs=100,
            grace_period=10,
            reduction_factor=3
        )

        assert scheduler is not None
        # Verify it's an ASHAScheduler or similar
        assert hasattr(scheduler, 'on_trial_result')

        tuner.shutdown()


class TestOptunaIntegration:
    """Tests for Optuna search integration."""

    def test_optuna_search_integration(self):
        """Test Optuna search algorithm integration."""
        from tuning.ray_tuner import DistributedHyperparameterTuner

        if ray.is_initialized():
            ray.shutdown()

        tuner = DistributedHyperparameterTuner(num_gpus=0, num_cpus=2)

        search_alg = tuner.create_search_algorithm()

        assert search_alg is not None

        tuner.shutdown()


class TestRunSearch:
    """Tests for running hyperparameter search."""

    @pytest.mark.slow
    def test_run_search_completes(self):
        """Test search completes with minimal samples."""
        from tuning.ray_tuner import DistributedHyperparameterTuner

        if ray.is_initialized():
            ray.shutdown()

        tuner = DistributedHyperparameterTuner(num_gpus=0, num_cpus=2)

        # Run with very few samples for testing
        result = tuner.run_search(
            num_samples=2,
            max_epochs=2,
            grace_period=1
        )

        assert result is not None

        tuner.shutdown()


class TestBestConfig:
    """Tests for retrieving best configuration."""

    @pytest.mark.slow
    def test_get_best_config(self):
        """Test getting best configuration after search."""
        from tuning.ray_tuner import DistributedHyperparameterTuner

        if ray.is_initialized():
            ray.shutdown()

        tuner = DistributedHyperparameterTuner(num_gpus=0, num_cpus=2)

        # Run minimal search
        tuner.run_search(num_samples=2, max_epochs=2)

        best_config = tuner.get_best_config()

        assert best_config is not None
        assert isinstance(best_config, dict)

        tuner.shutdown()


class TestTrialResults:
    """Tests for trial results."""

    @pytest.mark.slow
    def test_trial_results_dataframe(self):
        """Test getting results as DataFrame."""
        from tuning.ray_tuner import DistributedHyperparameterTuner

        if ray.is_initialized():
            ray.shutdown()

        tuner = DistributedHyperparameterTuner(num_gpus=0, num_cpus=2)

        tuner.run_search(num_samples=2, max_epochs=2)

        df = tuner.get_analysis_df()

        assert df is not None
        assert len(df) > 0

        tuner.shutdown()


class TestResourceAllocation:
    """Tests for resource allocation."""

    def test_resource_allocation(self):
        """Test resource allocation configuration."""
        from tuning.ray_tuner import DistributedHyperparameterTuner

        if ray.is_initialized():
            ray.shutdown()

        tuner = DistributedHyperparameterTuner(
            num_gpus=0,
            num_cpus=4,
            cpus_per_trial=2,
            gpus_per_trial=0
        )

        resources = tuner.get_resources_per_trial()

        assert resources['cpu'] == 2
        assert resources['gpu'] == 0

        tuner.shutdown()


class TestEarlyStopping:
    """Tests for early stopping."""

    def test_early_stopping_configuration(self):
        """Test early stopping is configured."""
        from tuning.ray_tuner import DistributedHyperparameterTuner

        if ray.is_initialized():
            ray.shutdown()

        tuner = DistributedHyperparameterTuner(num_gpus=0, num_cpus=2)

        scheduler = tuner.create_scheduler(
            max_epochs=100,
            grace_period=10,
            reduction_factor=3
        )

        # ASHA provides early stopping via grace period
        assert scheduler is not None

        tuner.shutdown()
