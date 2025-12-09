"""
Distributed hyperparameter optimization using Ray Tune.
Supports Optuna-based Bayesian search with early stopping.
"""

from typing import Dict, Any, Optional, Callable
import os
import tempfile

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    import ray
    from ray import tune
    from ray.tune.schedulers import ASHAScheduler
    from ray.tune.search.optuna import OptunaSearch
    from ray.tune import ResultGrid
    RAY_AVAILABLE = True
except ImportError:
    RAY_AVAILABLE = False

import pandas as pd


class DistributedHyperparameterTuner:
    """
    Distributed hyperparameter optimization using Ray Tune.
    Supports Optuna-based Bayesian search with early stopping.
    """

    def __init__(
        self,
        num_gpus: int = 1,
        num_cpus: int = 24,
        cpus_per_trial: int = 2,
        gpus_per_trial: float = 0,
        results_dir: str = "ray_results",
        auto_init: bool = True
    ):
        """
        Initialize tuner.

        Args:
            num_gpus: Total GPUs available
            num_cpus: Total CPUs available
            cpus_per_trial: CPUs per trial
            gpus_per_trial: GPUs per trial (can be fractional)
            results_dir: Directory for results
            auto_init: Whether to auto-initialize Ray
        """
        if not RAY_AVAILABLE:
            raise ImportError("Ray is required for DistributedHyperparameterTuner")

        self.num_gpus = num_gpus
        self.num_cpus = num_cpus
        self.cpus_per_trial = cpus_per_trial
        self.gpus_per_trial = gpus_per_trial
        self.results_dir = results_dir

        self.search_space = self.define_search_space()
        self._analysis = None
        self._best_config = None

        # Initialize Ray if requested and not already running
        if auto_init and not ray.is_initialized():
            ray.init(
                num_gpus=num_gpus,
                num_cpus=num_cpus,
                include_dashboard=False,
                ignore_reinit_error=True
            )

    def define_search_space(self) -> Dict[str, Any]:
        """
        Define hyperparameter search space.

        Returns:
            Dictionary defining search space
        """
        return {
            "learning_rate": tune.loguniform(1e-5, 1e-2),
            "batch_size": tune.choice([32, 64, 128, 256]),
            "hidden_dim": tune.choice([128, 256, 512, 1024]),
            "dropout": tune.uniform(0.1, 0.5),
            "weight_decay": tune.loguniform(1e-6, 1e-2),
            "num_layers": tune.randint(2, 6),
            "optimizer": tune.choice(["adam", "adamw", "sgd"]),
        }

    def set_search_space(self, search_space: Dict[str, Any]):
        """
        Set custom search space.

        Args:
            search_space: Custom search space dictionary
        """
        self.search_space = search_space

    def training_function(self, config: Dict[str, Any]):
        """
        Training function executed for each trial.
        Override this for custom training logic.

        Args:
            config: Hyperparameter configuration
        """
        # Create synthetic data for demonstration
        np.random.seed(42)
        X = np.random.randn(1000, 20).astype(np.float32)
        y = np.random.randint(0, 5, 1000)

        X_train = torch.from_numpy(X[:800])
        y_train = torch.from_numpy(y[:800])
        X_val = torch.from_numpy(X[800:])
        y_val = torch.from_numpy(y[800:])

        train_dataset = TensorDataset(X_train, y_train)
        val_dataset = TensorDataset(X_val, y_val)

        train_loader = DataLoader(
            train_dataset,
            batch_size=config.get("batch_size", 64),
            shuffle=True
        )
        val_loader = DataLoader(val_dataset, batch_size=64)

        # Create model
        model = self._create_model(config, input_dim=20, output_dim=5)

        # Create optimizer
        optimizer = self._create_optimizer(model, config)

        criterion = nn.CrossEntropyLoss()

        # Training loop
        max_epochs = config.get("max_epochs", 10)

        for epoch in range(max_epochs):
            # Train
            model.train()
            train_loss = 0.0
            for data, target in train_loader:
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            train_loss /= len(train_loader)

            # Validate
            model.eval()
            val_loss = 0.0
            correct = 0
            total = 0

            with torch.no_grad():
                for data, target in val_loader:
                    output = model(data)
                    val_loss += criterion(output, target).item()
                    pred = output.argmax(dim=1)
                    correct += (pred == target).sum().item()
                    total += target.size(0)

            val_loss /= len(val_loader)
            val_accuracy = correct / total

            # Report metrics to Ray
            tune.report(
                loss=val_loss,
                accuracy=val_accuracy,
                train_loss=train_loss
            )

    def _create_model(
        self,
        config: Dict[str, Any],
        input_dim: int,
        output_dim: int
    ) -> nn.Module:
        """Create model based on config."""
        hidden_dim = config.get("hidden_dim", 256)
        dropout = config.get("dropout", 0.1)
        num_layers = config.get("num_layers", 3)

        layers = []
        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))

        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

        layers.append(nn.Linear(hidden_dim, output_dim))

        return nn.Sequential(*layers)

    def _create_optimizer(
        self,
        model: nn.Module,
        config: Dict[str, Any]
    ) -> torch.optim.Optimizer:
        """Create optimizer based on config."""
        lr = config.get("learning_rate", 0.001)
        weight_decay = config.get("weight_decay", 1e-5)
        optimizer_name = config.get("optimizer", "adam")

        if optimizer_name == "adam":
            return torch.optim.Adam(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif optimizer_name == "adamw":
            return torch.optim.AdamW(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif optimizer_name == "sgd":
            return torch.optim.SGD(
                model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                momentum=0.9
            )
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")

    def create_scheduler(
        self,
        max_epochs: int = 100,
        grace_period: int = 10,
        reduction_factor: int = 3
    ):
        """
        Create ASHA scheduler for early stopping.

        Args:
            max_epochs: Maximum training epochs
            grace_period: Minimum epochs before stopping
            reduction_factor: Halving rate for trials

        Returns:
            ASHAScheduler instance
        """
        return ASHAScheduler(
            metric="loss",
            mode="min",
            max_t=max_epochs,
            grace_period=grace_period,
            reduction_factor=reduction_factor
        )

    def create_search_algorithm(self):
        """
        Create Optuna search algorithm.

        Returns:
            OptunaSearch instance
        """
        return OptunaSearch(
            metric="loss",
            mode="min"
        )

    def get_resources_per_trial(self) -> Dict[str, float]:
        """
        Get resource allocation per trial.

        Returns:
            Dictionary of resources
        """
        return {
            "cpu": self.cpus_per_trial,
            "gpu": self.gpus_per_trial
        }

    def run_search(
        self,
        num_samples: int = 50,
        max_epochs: int = 100,
        grace_period: int = 10,
        reduction_factor: int = 3,
        training_function: Optional[Callable] = None
    ) -> ResultGrid:
        """
        Run distributed hyperparameter search.

        Args:
            num_samples: Number of trials to run
            max_epochs: Maximum epochs per trial
            grace_period: Minimum epochs before early stopping
            reduction_factor: ASHA reduction factor
            training_function: Custom training function (optional)

        Returns:
            ResultGrid with trial results
        """
        # Use custom training function if provided
        train_fn = training_function or self.training_function

        # Add max_epochs to config
        search_space = self.search_space.copy()
        search_space["max_epochs"] = max_epochs

        # Create scheduler and search algorithm
        scheduler = self.create_scheduler(
            max_epochs=max_epochs,
            grace_period=grace_period,
            reduction_factor=reduction_factor
        )

        search_alg = self.create_search_algorithm()

        # Run tuning
        tuner = tune.Tuner(
            train_fn,
            param_space=search_space,
            tune_config=tune.TuneConfig(
                num_samples=num_samples,
                scheduler=scheduler,
                search_alg=search_alg,
            ),
            run_config=ray.train.RunConfig(
                storage_path=os.path.join(tempfile.gettempdir(), self.results_dir),
                verbose=0
            )
        )

        results = tuner.fit()
        self._analysis = results

        # Store best config
        self._best_config = results.get_best_result(
            metric="loss",
            mode="min"
        ).config

        return results

    def get_best_config(self) -> Dict[str, Any]:
        """
        Return best hyperparameter configuration.

        Returns:
            Best configuration dictionary
        """
        if self._best_config is None:
            raise ValueError("No search has been run yet")
        return self._best_config

    def get_analysis_df(self) -> pd.DataFrame:
        """
        Return DataFrame with all trial results.

        Returns:
            DataFrame of results
        """
        if self._analysis is None:
            raise ValueError("No search has been run yet")

        return self._analysis.get_dataframe()

    def get_best_result(self):
        """
        Get the best result object.

        Returns:
            Best result from search
        """
        if self._analysis is None:
            raise ValueError("No search has been run yet")

        return self._analysis.get_best_result(metric="loss", mode="min")

    def shutdown(self):
        """Shutdown Ray."""
        if ray.is_initialized():
            ray.shutdown()
