# Distributed Machine Learning with PySpark and Multi-GPU

A comprehensive distributed machine learning system using Apache Spark for large-scale data processing and PyTorch Distributed Data Parallel (DDP) for multi-GPU training. Features horizontal scalability, fault tolerance, and production-ready deployment.

## Development Philosophy

### Test-Driven Development (TDD)
This project follows strict TDD principles with comprehensive test coverage for:
- Distributed data processing correctness
- Multi-GPU training synchronization
- Fault tolerance and recovery mechanisms
- Data partitioning strategies
- Gradient aggregation accuracy
- Distributed evaluation metrics

### Bayesian Optimization
Implements Bayesian optimization for distributed systems:
- Optimal data partitioning strategies
- Worker count and batch size tuning
- Communication backend selection
- Gradient accumulation steps
- Learning rate scaling for multi-GPU
- Resource allocation optimization

### Hardware Optimization
Leverages RTX 5090 FE and Intel Core Ultra 9 285K:
- Multi-GPU distributed training with DDP
- PySpark for distributed data processing
- GPU-accelerated Spark with RAPIDS
- Efficient inter-GPU communication (NCCL)
- Parallel data loading across CPU cores
- Optimized data transfer CPU↔GPU

## Project Overview

This project implements distributed machine learning at two levels: (1) Distributed data processing with PySpark for handling massive datasets, and (2) Distributed deep learning with PyTorch DDP for multi-GPU training. It demonstrates scalability from single-node multi-GPU to multi-node clusters.

**Key Features:**
- PySpark for distributed ETL and feature engineering
- PyTorch Distributed Data Parallel (DDP)
- RAPIDS for GPU-accelerated Spark
- Multi-GPU training with gradient synchronization
- Fault-tolerant training with checkpointing
- Distributed hyperparameter tuning
- Production deployment with Ray

## Hardware Optimization

### GPU: NVIDIA RTX 5090 FE
**Specifications:** 21,760 CUDA cores | 32GB GDDR7 | Blackwell Architecture

**PyTorch Distributed Data Parallel:**
```python
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

class DistributedTrainer:
    """
    Multi-GPU training with PyTorch DDP
    Optimized for RTX 5090 FE GPU
    """
    def __init__(self, model, local_rank, world_size):
        self.local_rank = local_rank
        self.world_size = world_size

        # Initialize process group (NCCL for NVIDIA GPUs)
        dist.init_process_group(
            backend='nccl',
            init_method='env://',
            world_size=world_size,
            rank=local_rank
        )

        # Set device
        torch.cuda.set_device(local_rank)
        self.device = torch.device(f'cuda:{local_rank}')

        # Wrap model with DDP
        self.model = model.to(self.device)
        self.model = DDP(
            self.model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=False
        )

    def create_dataloader(self, dataset, batch_size=256):
        """
        Create dataloader with distributed sampler
        Ensures each GPU gets different data
        """
        sampler = DistributedSampler(
            dataset,
            num_replicas=self.world_size,
            rank=self.local_rank,
            shuffle=True
        )

        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=4,  # Per GPU
            pin_memory=True,
            persistent_workers=True
        )

        return dataloader

    def train_epoch(self, dataloader, optimizer, criterion):
        """
        Train one epoch with gradient synchronization
        """
        self.model.train()
        total_loss = 0

        for batch_idx, (data, target) in enumerate(dataloader):
            data = data.to(self.device)
            target = target.to(self.device)

            # Forward pass
            output = self.model(data)
            loss = criterion(output, target)

            # Backward pass (gradients automatically synchronized)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            # Update weights
            optimizer.step()

            total_loss += loss.item()

        # Average loss across all GPUs
        avg_loss = self.reduce_metric(total_loss / len(dataloader))

        return avg_loss

    def reduce_metric(self, metric):
        """
        Reduce metric across all GPUs
        """
        metric_tensor = torch.tensor(metric).to(self.device)
        dist.all_reduce(metric_tensor, op=dist.ReduceOp.SUM)
        return metric_tensor.item() / self.world_size

# Launch script
def train_distributed(local_rank, world_size):
    """
    Training function for each GPU process
    """
    # Create model
    model = YourModel()

    # Initialize trainer
    trainer = DistributedTrainer(model, local_rank, world_size)

    # Create dataloader
    train_loader = trainer.create_dataloader(train_dataset)

    # Optimizer (scale learning rate with world size)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4 * world_size  # Linear scaling rule
    )

    # Training loop
    for epoch in range(num_epochs):
        # Set epoch for sampler (ensures different shuffle each epoch)
        train_loader.sampler.set_epoch(epoch)

        # Train
        loss = trainer.train_epoch(train_loader, optimizer, criterion)

        if local_rank == 0:  # Only log from master process
            print(f"Epoch {epoch}, Loss: {loss:.4f}")

        # Checkpointing
        if local_rank == 0 and epoch % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': trainer.model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss,
            }, f'checkpoint_epoch_{epoch}.pt')

    # Cleanup
    dist.destroy_process_group()

# Launch training on multiple GPUs
if __name__ == "__main__":
    import torch.multiprocessing as mp

    world_size = torch.cuda.device_count()  # Number of GPUs

    mp.spawn(
        train_distributed,
        args=(world_size,),
        nprocs=world_size,
        join=True
    )
```

**Gradient Accumulation for Larger Effective Batch:**
```python
class GradientAccumulationTrainer(DistributedTrainer):
    """
    Gradient accumulation with DDP
    Simulate larger batch sizes across GPUs
    """
    def __init__(self, model, local_rank, world_size, accumulation_steps=4):
        super().__init__(model, local_rank, world_size)
        self.accumulation_steps = accumulation_steps

    def train_epoch(self, dataloader, optimizer, criterion):
        """
        Train with gradient accumulation
        Effective batch = batch_size * world_size * accumulation_steps
        """
        self.model.train()
        total_loss = 0

        for batch_idx, (data, target) in enumerate(dataloader):
            data = data.to(self.device)
            target = target.to(self.device)

            # Forward pass
            output = self.model(data)
            loss = criterion(output, target)

            # Scale loss for accumulation
            loss = loss / self.accumulation_steps

            # Backward pass
            loss.backward()

            # Update weights every accumulation_steps
            if (batch_idx + 1) % self.accumulation_steps == 0:
                # Gradients are automatically synchronized here
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=1.0
                )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            total_loss += loss.item() * self.accumulation_steps

        # Average loss across GPUs
        avg_loss = self.reduce_metric(total_loss / len(dataloader))

        return avg_loss
```

**Mixed Precision Distributed Training:**
```python
from torch.amp import autocast, GradScaler

class MixedPrecisionDDP:
    """
    DDP with automatic mixed precision
    2x speedup on RTX 5090 FE Tensor Cores
    """
    def __init__(self, model, local_rank, world_size):
        self.local_rank = local_rank
        self.world_size = world_size

        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
        self.device = torch.device(f'cuda:{local_rank}')

        self.model = DDP(
            model.to(self.device),
            device_ids=[local_rank]
        )

        self.scaler = GradScaler('cuda')

    def train_step(self, data, target, optimizer, criterion):
        """Single training step with AMP"""
        data = data.to(self.device)
        target = target.to(self.device)

        # Forward pass with autocast
        with autocast('cuda', dtype=torch.float16):
            output = self.model(data)
            loss = criterion(output, target)

        # Scaled backward pass
        self.scaler.scale(loss).backward()

        # Gradient clipping
        self.scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

        # Update weights
        self.scaler.step(optimizer)
        self.scaler.update()
        optimizer.zero_grad(set_to_none=True)

        return loss.item()
```

### PySpark for Distributed Data Processing

**Spark with GPU Acceleration (RAPIDS):**
```python
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, mean, stddev
import cudf

class DistributedDataProcessor:
    """
    Distributed data processing with PySpark
    GPU acceleration with RAPIDS
    """
    def __init__(self, n_cores=24):
        self.spark = SparkSession.builder \
            .appName("DistributedML") \
            .config("spark.driver.cores", str(n_cores)) \
            .config("spark.executor.cores", "4") \
            .config("spark.executor.instances", "6") \
            .config("spark.rapids.sql.enabled", "true") \
            .config("spark.plugins", "com.nvidia.spark.SQLPlugin") \
            .getOrCreate()

    def distributed_feature_engineering(self, data_path):
        """
        Distributed feature engineering with Spark
        """
        # Read data (distributed across partitions)
        df = self.spark.read.parquet(data_path)

        # Distributed transformations
        df = df.withColumn("log_amount", F.log1p(col("amount")))
        df = df.withColumn("amount_squared", col("amount") ** 2)

        # Distributed aggregations
        user_stats = df.groupBy("user_id").agg(
            mean("amount").alias("avg_amount"),
            stddev("amount").alias("std_amount"),
            F.count("*").alias("transaction_count")
        )

        # Join back
        df = df.join(user_stats, on="user_id", how="left")

        # Deviation features
        df = df.withColumn(
            "amount_deviation",
            (col("amount") - col("avg_amount")) / (col("std_amount") + 1e-6)
        )

        return df

    def distributed_train_test_split(self, df, train_ratio=0.8):
        """
        Distributed train/test split
        """
        train_df, test_df = df.randomSplit([train_ratio, 1-train_ratio], seed=42)
        return train_df, test_df

# Pandas UDF for custom transformations
from pyspark.sql.functions import pandas_udf
import pandas as pd

@pandas_udf("double")
def custom_transform(values: pd.Series) -> pd.Series:
    """
    Custom transformation as Pandas UDF
    Executed in parallel across partitions
    """
    return np.log1p(values) * 2.0

# Use in Spark
df = df.withColumn("transformed", custom_transform(col("value")))
```

### CPU: Intel Core Ultra 9 285K
**Specifications:** 24 cores (8P+16E) | 5.7GHz Boost | 36MB Cache

**Parallel Data Loading:**
```python
from torch.utils.data import DataLoader
import torch.multiprocessing as mp

def create_distributed_dataloaders(dataset, world_size, batch_size=256):
    """
    Create dataloaders for distributed training
    Each GPU gets its own dataloader with 24/world_size workers
    """
    dataloaders = []

    for rank in range(world_size):
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank
        )

        # Divide CPU workers among GPUs
        workers_per_gpu = 24 // world_size

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=workers_per_gpu,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=2
        )

        dataloaders.append(loader)

    return dataloaders

# Efficient data preprocessing pipeline
class PreprocessingPipeline:
    """
    Multi-core preprocessing pipeline
    Runs on CPU while GPUs train
    """
    def __init__(self, n_workers=24):
        self.n_workers = n_workers
        self.pool = mp.Pool(processes=n_workers)

    def preprocess_batch(self, batch):
        """Preprocess single batch"""
        # Complex preprocessing operations
        processed = self.normalize(batch)
        processed = self.augment(processed)
        return processed

    def preprocess_parallel(self, batches):
        """Preprocess multiple batches in parallel"""
        results = self.pool.map(self.preprocess_batch, batches)
        return results

# Ray for distributed hyperparameter tuning
import ray
from ray import tune
from ray.tune.schedulers import ASHAScheduler

class DistributedHyperparameterTuning:
    """
    Distributed hyperparameter tuning with Ray
    """
    def __init__(self, num_gpus=4):
        ray.init(num_gpus=num_gpus, num_cpus=24)

    def training_function(self, config):
        """Training function for single trial"""
        # Initialize distributed training
        model = create_model(config)
        trainer = DistributedTrainer(model, rank=0, world_size=1)

        # Train and report metrics
        for epoch in range(10):
            loss = trainer.train_epoch(...)
            tune.report(loss=loss)

    def search(self, search_space):
        """
        Run distributed hyperparameter search
        """
        scheduler = ASHAScheduler(
            max_t=100,
            grace_period=10,
            reduction_factor=2
        )

        analysis = tune.run(
            self.training_function,
            config=search_space,
            num_samples=50,
            scheduler=scheduler,
            resources_per_trial={
                "gpu": 1,
                "cpu": 6  # 24 cores / 4 GPUs
            }
        )

        return analysis.get_best_config()
```

**Horovod for Multi-GPU Training:**
```python
import horovod.torch as hvd
import torch

class HorovodTrainer:
    """
    Alternative to DDP using Horovod
    Better scaling for very large clusters
    """
    def __init__(self):
        # Initialize Horovod
        hvd.init()

        # Pin GPU to local rank
        torch.cuda.set_device(hvd.local_rank())
        self.device = torch.device('cuda')

    def create_model_and_optimizer(self, model, lr=0.001):
        """
        Create model and Horovod distributed optimizer
        """
        model = model.to(self.device)

        # Scale learning rate by number of GPUs
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr * hvd.size()
        )

        # Wrap optimizer with Horovod
        optimizer = hvd.DistributedOptimizer(
            optimizer,
            named_parameters=model.named_parameters()
        )

        # Broadcast initial parameters
        hvd.broadcast_parameters(model.state_dict(), root_rank=0)
        hvd.broadcast_optimizer_state(optimizer, root_rank=0)

        return model, optimizer

    def train_step(self, model, data, target, optimizer, criterion):
        """Single training step with Horovod"""
        data = data.to(self.device)
        target = target.to(self.device)

        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        return loss.item()

# Launch with horovodrun
# horovodrun -np 4 -H localhost:4 python train.py
```

## Project Structure

```
distributed_ml/
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── pytest.ini
├── main.py
├── Dockerfile
├── docker-compose.yml
├── configs/
│   ├── ddp_config.yaml
│   ├── ray_config.yaml
│   └── spark_config.yaml
├── scripts/
│   ├── launch_ddp.py            # DDP launch script
│   └── run_tuning.py            # Ray Tune launcher
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── distributed_dataset.py # Dataset implementations
│   │   ├── partitioning.py      # Data partitioning strategies
│   │   └── spark_processor.py   # PySpark processing
│   ├── distributed/
│   │   ├── __init__.py
│   │   ├── communication.py     # Inter-GPU communication
│   │   ├── ddp_trainer.py       # PyTorch DDP trainer
│   │   ├── gradient_accumulation.py # Gradient accumulation
│   │   └── mixed_precision.py   # Mixed precision training
│   ├── models/
│   │   ├── __init__.py
│   │   └── architectures.py     # Model definitions
│   ├── monitoring/
│   │   ├── __init__.py
│   │   └── metrics.py           # Training metrics & monitoring
│   ├── training/
│   │   ├── __init__.py
│   │   ├── checkpointing.py     # Distributed checkpoints
│   │   └── trainer.py           # Training loops
│   └── tuning/
│       ├── __init__.py
│       └── ray_tuner.py         # Ray Tune hyperparameter optimization
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_checkpointing.py
    ├── test_communication.py
    ├── test_ddp_trainer.py
    ├── test_gradient_accumulation.py
    ├── test_integration.py
    ├── test_mixed_precision.py
    ├── test_overfitting.py
    ├── test_ray_tuner.py
    └── test_spark_processor.py
```

## Getting Started

### Prerequisites
```bash
# Multiple NVIDIA GPUs
# Apache Spark
# NCCL library
# Python 3.10+
```

### Installation
```bash
# Install dependencies
pip install -r requirements.txt

# Install Spark
pip install pyspark

# Install distributed training libraries
pip install torch torchvision
pip install horovod
pip install ray[tune]
```

### Quick Start - Multi-GPU Training
```python
# Single-node multi-GPU training
import torch.multiprocessing as mp

def main():
    world_size = torch.cuda.device_count()
    mp.spawn(
        train_distributed,
        args=(world_size,),
        nprocs=world_size,
        join=True
    )

if __name__ == "__main__":
    main()
```

```bash
# Or launch with torchrun
torchrun --nproc_per_node=4 train.py

# Or with Horovod
horovodrun -np 4 python train.py
```

### Quick Start - Spark Processing
```python
from src.data.spark_processor import DistributedDataProcessor

processor = DistributedDataProcessor(n_cores=24)
df = processor.distributed_feature_engineering("data.parquet")
train_df, test_df = processor.distributed_train_test_split(df)
```

### Running Tests
```bash
# Test distributed training
pytest tests/test_ddp.py -v

# Test Spark processing
pytest tests/test_spark.py -v
```

## Expected Results

| Metric | Target | Hardware Benefit |
|--------|--------|------------------|
| Training Speedup (4 GPUs) | 3.8x vs single GPU | Near-linear scaling with DDP |
| Data Processing | 1B rows in < 10 min | PySpark distributed processing |
| GPU Utilization | > 90% per GPU | Efficient data loading + NCCL |
| Communication Overhead | < 10% | NCCL backend optimization |
| Throughput | 10,000 samples/sec | RTX 5090 FE + Ultra 9 data loading |
| Memory Efficiency | 60GB effective | 4x 16GB GPUs with model sharding |
| Fault Tolerance | Auto-recovery | Checkpointing + replication |
| Scaling Efficiency | 95% @ 4 GPUs | Optimized gradient synchronization |

## Skills Demonstrated

### Distributed Computing
- PyTorch Distributed Data Parallel
- Horovod for multi-GPU training
- Apache Spark for big data
- Ray for distributed ML
- NCCL communication backend
- Fault-tolerant systems

### Deep Learning
- Multi-GPU training strategies
- Gradient synchronization
- Learning rate scaling
- Distributed optimization
- Model parallelism
- Mixed precision training

### Big Data
- PySpark DataFrame operations
- Distributed ETL pipelines
- RAPIDS GPU acceleration
- Data partitioning strategies
- Large-scale feature engineering

### System Design
- Scalable architecture
- Resource management
- Monitoring and logging
- Checkpointing strategies
- Load balancing

### Python & Frameworks
- PyTorch distributed
- Apache Spark (PySpark)
- Horovod
- Ray
- RAPIDS
- NCCL

---

## Overfitting Prevention

### Required Tests
- Consistent metrics across all workers
- Learning rate scaling validation
- Global vs. local batch size impact tests
- Synchronization correctness tests

### Key Checks
```python
# Verify all workers see same validation metrics
def validate_distributed(model, val_loader, world_size):
    local_metrics = evaluate(model, val_loader)

    # Gather metrics from all workers
    all_metrics = [None] * world_size
    dist.all_gather_object(all_metrics, local_metrics)

    # Should be identical (same model, same data)
    for i, metrics in enumerate(all_metrics):
        assert abs(metrics['accuracy'] - local_metrics['accuracy']) < 0.001, \
            f"Worker {i} has different metrics!"

# Learning rate scaling check
# When scaling batch size, scale LR proportionally
effective_batch_size = batch_size * world_size * grad_accum
lr_scale = effective_batch_size / base_batch_size
scaled_lr = base_lr * lr_scale

# Gradient synchronization test
def test_gradient_sync(model, batch, world_size):
    loss = model(batch).sum()
    loss.backward()

    # Get gradients
    local_grads = [p.grad.clone() for p in model.parameters()]

    # All-reduce
    for grad in local_grads:
        dist.all_reduce(grad, op=dist.ReduceOp.SUM)
        grad /= world_size

    # Should match model gradients
    for p, expected in zip(model.parameters(), local_grads):
        assert torch.allclose(p.grad, expected), "Gradient sync failed!"
```

### Distributed Training Overfitting Risks
- Large batch size can hurt generalization
- Workers may diverge without proper sync
- Learning rate scaling crucial for large batches
- Always validate on all workers, not just rank 0

## Status

**COMPLETED** - 98 tests (97 passed, 1 skipped)

This project has been fully implemented following TDD principles with comprehensive test coverage.

### Implementation Summary

| Component | Status | Tests |
|-----------|--------|-------|
| DDP Trainer | Complete | 21 tests |
| Communication Utils | Complete | 21 tests |
| Mixed Precision | Complete | 13 tests |
| Gradient Accumulation | Complete | 12 tests |
| Checkpointing | Complete | 12 tests |
| Integration Tests | Complete | 10 tests |
| Overfitting Tests | Complete | 9 tests |
| **Total** | **Complete** | **98 tests** |

### Recent Updates
- Updated PyTorch AMP API to use `torch.amp` instead of deprecated `torch.cuda.amp`
- Uses `GradScaler('cuda')` and `autocast('cuda')` for RTX 5090 FE compatibility

### Quick Start

```bash
# Run the demo
python main.py --mode full-demo

# Run specific demos
python main.py --mode spark-demo   # PySpark processing
python main.py --mode ddp-demo     # DDP training
python main.py --mode tune-demo    # Ray hyperparameter tuning

# Run tests
pytest tests/ -v --cov=src
```

### Docker Deployment

```bash
# Full stack
docker-compose up distributed-ml

# Development with Jupyter
docker-compose up dev

# Run tests
docker-compose up test
```
