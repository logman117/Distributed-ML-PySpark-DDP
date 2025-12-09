"""
Unified demo script for Distributed Machine Learning System.
Demonstrates PySpark processing, PyTorch DDP training, and Ray Tune hyperparameter optimization.

Usage:
    python main.py --mode spark-demo     # PySpark data processing demo
    python main.py --mode ddp-demo       # Distributed Data Parallel training demo
    python main.py --mode tune-demo      # Ray Tune hyperparameter search demo
    python main.py --mode full-demo      # Complete pipeline demo
    python main.py --mode test           # Run tests
"""

import argparse
import os
import sys
import time
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from models.architectures import SimpleNet, DeepNet, create_model
from distributed.ddp_trainer import DDPTrainer
from distributed.gradient_accumulation import GradientAccumulationDDP
from distributed.mixed_precision import MixedPrecisionDDP
from training.checkpointing import DistributedCheckpointer
from monitoring.metrics import TrainingMetrics


def print_header(title: str):
    """Print formatted header."""
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60 + "\n")


def create_synthetic_dataset(
    n_samples: int = 10000,
    n_features: int = 20,
    n_classes: int = 5,
    seed: int = 42
):
    """Create synthetic classification dataset."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Generate features
    X = np.random.randn(n_samples, n_features).astype(np.float32)

    # Generate labels with some structure
    weights = np.random.randn(n_features, n_classes)
    logits = X @ weights
    y = logits.argmax(axis=1)

    # Add some noise
    noise_mask = np.random.random(n_samples) < 0.1
    y[noise_mask] = np.random.randint(0, n_classes, noise_mask.sum())

    return X, y


def spark_demo():
    """Demonstrate PySpark data processing."""
    print_header("PySpark Data Processing Demo")

    try:
        from data.spark_processor import SparkDataProcessor
        import pandas as pd
    except ImportError as e:
        print(f"PySpark not available: {e}")
        print("Install with: pip install pyspark pyarrow")
        return

    # Create synthetic data
    print("Creating synthetic dataset...")
    np.random.seed(42)
    n_samples = 100000

    df = pd.DataFrame({
        'id': range(n_samples),
        'feature_1': np.random.randn(n_samples),
        'feature_2': np.random.randn(n_samples),
        'feature_3': np.random.uniform(0, 100, n_samples),
        'feature_4': np.random.exponential(2, n_samples),
        'category': np.random.choice(['A', 'B', 'C', 'D'], n_samples),
        'label': np.random.randint(0, 3, n_samples)
    })

    print(f"Dataset shape: {df.shape}")

    # Initialize Spark processor
    print("\nInitializing Spark processor...")
    processor = SparkDataProcessor(
        app_name="DistributedML_Demo",
        n_cores=4,  # Use 4 cores for demo
        driver_memory="2g"
    )

    # Convert to Spark DataFrame
    print("Converting to Spark DataFrame...")
    spark_df = processor.spark.createDataFrame(df)

    # Apply feature engineering
    print("Applying distributed feature engineering...")
    start_time = time.time()
    result_df = processor.distributed_feature_engineering(spark_df)
    eng_time = time.time() - start_time
    print(f"  Feature engineering completed in {eng_time:.2f}s")

    # Apply log transformation
    print("Applying log transformations...")
    result_df = processor.apply_log_transform(result_df, ['feature_3', 'feature_4'])

    # Create aggregation features
    print("Creating aggregation features...")
    result_df = processor.create_aggregation_features(
        result_df,
        group_col='category',
        agg_col='feature_1',
        agg_funcs=['mean', 'std']
    )

    # Stratified split
    print("Performing stratified train/test split...")
    train_df, test_df = processor.stratified_train_test_split(
        result_df,
        label_col='label',
        train_ratio=0.8
    )

    train_count = train_df.count()
    test_count = test_df.count()
    print(f"  Train samples: {train_count}")
    print(f"  Test samples: {test_count}")

    # Convert to PyTorch
    print("\nConverting to PyTorch dataset...")
    feature_cols = ['feature_1', 'feature_2', 'feature_3']
    train_dataset = processor.to_pytorch_dataset(
        train_df,
        feature_cols=feature_cols,
        label_col='label'
    )
    print(f"  PyTorch dataset size: {len(train_dataset)}")

    # Get stats
    stats = processor.get_stats()
    print(f"\nProcessing stats: {stats}")

    processor.stop()
    print("\nSpark demo completed!")


def ddp_demo():
    """Demonstrate Distributed Data Parallel training."""
    print_header("PyTorch DDP Training Demo")

    # Create dataset
    print("Creating synthetic dataset...")
    X, y = create_synthetic_dataset(n_samples=5000, n_features=20, n_classes=5)

    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y).long()
    )

    # Split into train/val
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # Create model
    print("\nCreating model...")
    model = create_model(
        model_type="deep",
        input_dim=20,
        hidden_dim=256,
        output_dim=5,
        dropout=0.2,
        num_blocks=3
    )
    print(f"Model parameters: {model.get_num_parameters():,}")

    # Initialize trainer (simulated single GPU)
    print("\nInitializing DDP trainer (simulated)...")
    trainer = MixedPrecisionDDP(
        model=model,
        local_rank=0,
        world_size=1,
        backend='gloo'  # Use gloo for CPU
    )

    # Create dataloaders
    train_loader = trainer.create_distributed_dataloader(
        train_dataset,
        batch_size=64,
        num_workers=0
    )
    val_loader = trainer.create_distributed_dataloader(
        val_dataset,
        batch_size=64,
        num_workers=0
    )

    # Training setup
    optimizer = torch.optim.AdamW(
        trainer.model.parameters(),
        lr=0.001,
        weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=20
    )
    criterion = nn.CrossEntropyLoss()

    # Training loop
    print("\nStarting training...")
    metrics = TrainingMetrics()
    num_epochs = 20

    for epoch in range(num_epochs):
        start_time = time.time()

        # Train
        train_loader.sampler.set_epoch(epoch)
        train_loss = trainer.train_epoch(train_loader, optimizer, criterion)

        # Evaluate
        val_loss, val_accuracy = trainer.evaluate(val_loader, criterion)

        epoch_time = time.time() - start_time

        # Log metrics
        metrics.log_epoch(
            train_loss=train_loss,
            val_loss=val_loss,
            val_accuracy=val_accuracy,
            lr=optimizer.param_groups[0]['lr'],
            epoch_time=epoch_time
        )

        # Step scheduler
        scheduler.step()

        # Print progress
        if (epoch + 1) % 5 == 0:
            print(
                f"Epoch {epoch + 1:3d}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_accuracy:.4f} | "
                f"Time: {epoch_time:.2f}s"
            )

    # Summary
    summary = metrics.get_summary()
    print("\nTraining Summary:")
    print(f"  Best epoch: {summary['best_epoch'] + 1}")
    print(f"  Best val loss: {summary['best_val_loss']:.4f}")
    print(f"  Best val accuracy: {summary['best_val_accuracy']:.4f}")
    print(f"  Total training time: {summary['total_time']:.2f}s")

    print("\nDDP demo completed!")


def tune_demo():
    """Demonstrate Ray Tune hyperparameter optimization."""
    print_header("Ray Tune Hyperparameter Optimization Demo")

    try:
        from tuning.ray_tuner import DistributedHyperparameterTuner
    except ImportError as e:
        print(f"Ray not available: {e}")
        print("Install with: pip install 'ray[tune]' optuna")
        return

    print("Initializing Ray Tune...")
    tuner = DistributedHyperparameterTuner(
        num_gpus=0,
        num_cpus=4,  # Use 4 CPUs for demo
        cpus_per_trial=2,
        gpus_per_trial=0
    )

    print("\nSearch space:")
    for key, value in tuner.define_search_space().items():
        print(f"  {key}: {value}")

    print("\nRunning hyperparameter search (this may take a few minutes)...")
    print("  Num samples: 10")
    print("  Max epochs per trial: 10")

    start_time = time.time()
    results = tuner.run_search(
        num_samples=10,
        max_epochs=10,
        grace_period=3
    )
    search_time = time.time() - start_time

    print(f"\nSearch completed in {search_time:.2f}s")

    # Best config
    best_config = tuner.get_best_config()
    print("\nBest configuration found:")
    for key, value in best_config.items():
        if key != 'max_epochs':
            print(f"  {key}: {value}")

    # Results summary
    df = tuner.get_analysis_df()
    print(f"\nTotal trials: {len(df)}")

    tuner.shutdown()
    print("\nTune demo completed!")


def full_demo():
    """Run complete pipeline demonstration."""
    print_header("Complete Distributed ML Pipeline Demo")

    print("This demo showcases the full distributed ML system:\n")
    print("1. Data Processing (PySpark)")
    print("2. Model Training (PyTorch DDP)")
    print("3. Hyperparameter Tuning (Ray Tune)")

    # Run each component
    print("\n" + "-" * 40)
    print("Step 1: Data Processing")
    print("-" * 40)

    # Simplified Spark demo
    print("\nCreating synthetic dataset...")
    X, y = create_synthetic_dataset(n_samples=10000)
    print(f"Dataset shape: {X.shape}")

    print("\n" + "-" * 40)
    print("Step 2: Model Training")
    print("-" * 40)

    # Quick training demo
    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y).long()
    )

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    model = SimpleNet(input_dim=20, hidden_dim=128, output_dim=5)
    trainer = DDPTrainer(model, local_rank=0, world_size=1, backend='gloo')

    train_loader = trainer.create_distributed_dataloader(train_dataset, batch_size=64, num_workers=0)
    val_loader = trainer.create_distributed_dataloader(val_dataset, batch_size=64, num_workers=0)

    optimizer = torch.optim.Adam(trainer.model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    print("\nTraining for 10 epochs...")
    for epoch in range(10):
        train_loader.sampler.set_epoch(epoch)
        loss = trainer.train_epoch(train_loader, optimizer, criterion)

    val_loss, val_acc = trainer.evaluate(val_loader)
    print(f"Final validation accuracy: {val_acc:.4f}")

    print("\n" + "-" * 40)
    print("Step 3: Hyperparameter Tuning (Optional)")
    print("-" * 40)
    print("Skipping Ray Tune for quick demo. Run --mode tune-demo for full HPO.")

    print("\n" + "=" * 60)
    print(" Pipeline Complete!")
    print("=" * 60)
    print("\nThe distributed ML system supports:")
    print("  - Multi-GPU training with PyTorch DDP")
    print("  - Large-scale data processing with PySpark")
    print("  - Distributed hyperparameter tuning with Ray")
    print("  - Mixed precision training for 2x speedup")
    print("  - Gradient accumulation for large batches")
    print("  - Fault-tolerant checkpointing")


def run_tests():
    """Run test suite."""
    print_header("Running Test Suite")

    import subprocess
    result = subprocess.run(
        ['python', '-m', 'pytest', 'tests/', '-v', '--tb=short', '-x'],
        cwd=os.path.dirname(__file__)
    )
    return result.returncode


def main():
    parser = argparse.ArgumentParser(
        description="Distributed Machine Learning Demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py --mode spark-demo     # PySpark processing demo
    python main.py --mode ddp-demo       # DDP training demo
    python main.py --mode tune-demo      # Ray Tune HPO demo
    python main.py --mode full-demo      # Complete pipeline
    python main.py --mode test           # Run tests
        """
    )

    parser.add_argument(
        '--mode',
        type=str,
        default='full-demo',
        choices=['spark-demo', 'ddp-demo', 'tune-demo', 'full-demo', 'test'],
        help='Demo mode to run'
    )

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print(" Distributed Machine Learning System")
    print(" Project 21 - Capstone Project")
    print("=" * 60)

    if args.mode == 'spark-demo':
        spark_demo()
    elif args.mode == 'ddp-demo':
        ddp_demo()
    elif args.mode == 'tune-demo':
        tune_demo()
    elif args.mode == 'full-demo':
        full_demo()
    elif args.mode == 'test':
        sys.exit(run_tests())


if __name__ == "__main__":
    main()
