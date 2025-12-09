# Project 21: Distributed Machine Learning with PySpark and Multi-GPU

## Context

You are building the **CAPSTONE PROJECT** - the most advanced project in a portfolio of 21 ML/AI projects. **20 projects are complete**, and this final project demonstrates enterprise-scale distributed ML capabilities: PySpark for big data processing, PyTorch Distributed Data Parallel (DDP) for multi-GPU training, Ray for distributed hyperparameter tuning, and production-ready deployment with fault tolerance.

**Completed projects:** 01-20 (see main README.md for details)

**Why This Is The Capstone:**
- Combines ALL skills from previous projects
- Enterprise-scale data processing (billions of rows)
- Multi-GPU distributed training (linear scaling)
- Fault tolerance and production robustness
- Full MLOps integration with Project 20 components

## Project Location

```
C:\Users\logan\Downloads\resume projects\21_distributed_ml\
```

## Development Philosophy (MUST FOLLOW)

### 1. Test-Driven Development (TDD)
- Write ALL tests FIRST in `tests/` directory
- Follow RED -> GREEN -> REFACTOR cycle
- Minimum 85% code coverage (highest of all projects!)
- Test distributed operations with mock workers
- Run tests with: `pytest tests/ -v --cov=src`

### 2. Distributed Testing Strategy
- Unit tests with mocked distributed backends
- Integration tests with actual multi-process spawning
- Stress tests for fault tolerance verification
- Gradient synchronization correctness tests
- Data partitioning validation tests

### 3. Hardware Optimization (CRITICAL)
- **GPU**: Multiple RTX 5080s (simulated as single GPU with model parallelism concepts)
  - PyTorch DDP for distributed training
  - NCCL backend for GPU communication
  - Mixed precision (FP16) for 2x speedup
  - Dynamic batching across workers
- **CPU**: Intel Core Ultra 9 285K (24 cores)
  - PySpark local mode with all 24 cores
  - Parallel data loading per GPU worker
  - Ray distributed hyperparameter search
  - Async data preprocessing pipeline

### 4. Overfitting Prevention for Distributed ML
- Verify ALL workers compute identical validation metrics
- Learning rate scaling validation (linear scaling rule)
- Global batch size impact testing
- Gradient synchronization correctness verification
- Checkpoint consistency across workers

## Key Components to Build

### 1. PyTorch Distributed Data Parallel (DDP) Trainer
```python
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

class DDPTrainer:
    """
    Multi-GPU distributed trainer using PyTorch DDP.
    Handles process group initialization, model wrapping, and gradient sync.
    """
    def __init__(
        self,
        model: nn.Module,
        local_rank: int,
        world_size: int,
        backend: str = 'nccl'
    ):
        self.local_rank = local_rank
        self.world_size = world_size

        # Initialize process group
        dist.init_process_group(
            backend=backend,
            init_method='env://',
            world_size=world_size,
            rank=local_rank
        )

        # Set device and wrap model
        torch.cuda.set_device(local_rank)
        self.device = torch.device(f'cuda:{local_rank}')
        self.model = DDP(
            model.to(self.device),
            device_ids=[local_rank],
            output_device=local_rank
        )

    def create_distributed_dataloader(
        self,
        dataset,
        batch_size: int = 256,
        num_workers: int = 4
    ):
        """Create dataloader with distributed sampler."""
        sampler = DistributedSampler(
            dataset,
            num_replicas=self.world_size,
            rank=self.local_rank,
            shuffle=True
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True
        )

    def train_epoch(self, dataloader, optimizer, criterion):
        """Train one epoch with automatic gradient synchronization."""
        pass

    def reduce_metric(self, metric: float) -> float:
        """All-reduce metric across all workers."""
        pass

    def save_checkpoint(self, epoch: int, optimizer, path: str):
        """Save distributed checkpoint (only rank 0)."""
        pass

    def load_checkpoint(self, path: str, optimizer):
        """Load checkpoint with proper broadcasting."""
        pass
```

### 2. PySpark Distributed Data Processor
```python
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, FloatType
from pyspark.ml.feature import VectorAssembler, StandardScaler
import pandas as pd

class SparkDataProcessor:
    """
    Distributed data processing with PySpark.
    Handles ETL, feature engineering, and train/test splitting at scale.
    """
    def __init__(self, app_name: str = "DistributedML", n_cores: int = 24):
        self.spark = SparkSession.builder \
            .appName(app_name) \
            .config("spark.driver.cores", str(n_cores)) \
            .config("spark.sql.shuffle.partitions", "200") \
            .config("spark.driver.memory", "16g") \
            .getOrCreate()

    def load_data(self, path: str, format: str = "parquet"):
        """Load data with automatic partitioning."""
        pass

    def distributed_feature_engineering(self, df):
        """
        Apply transformations in distributed manner:
        - Log transformations
        - Aggregation features
        - Window functions
        - Cross-feature interactions
        """
        pass

    def distributed_preprocessing(self, df, feature_cols: list):
        """
        Distributed preprocessing:
        - StandardScaler across partitions
        - Missing value imputation
        - Outlier handling
        """
        pass

    def stratified_train_test_split(self, df, label_col: str, train_ratio: float = 0.8):
        """Distributed stratified split maintaining class balance."""
        pass

    def to_pytorch_dataset(self, df, feature_cols: list, label_col: str):
        """Convert Spark DataFrame to PyTorch Dataset for DDP training."""
        pass

    def get_stats(self):
        """Return processing statistics."""
        pass
```

### 3. Ray Distributed Hyperparameter Tuning
```python
import ray
from ray import tune
from ray.tune.schedulers import ASHAScheduler, PopulationBasedTraining
from ray.tune.search.optuna import OptunaSearch
from typing import Dict, Any

class DistributedHyperparameterTuner:
    """
    Distributed hyperparameter optimization using Ray Tune.
    Supports Optuna-based Bayesian search with early stopping.
    """
    def __init__(
        self,
        num_gpus: int = 1,
        num_cpus: int = 24,
        results_dir: str = "ray_results"
    ):
        ray.init(num_gpus=num_gpus, num_cpus=num_cpus)
        self.results_dir = results_dir

    def define_search_space(self) -> Dict[str, Any]:
        """Define hyperparameter search space."""
        return {
            "learning_rate": tune.loguniform(1e-5, 1e-2),
            "batch_size": tune.choice([32, 64, 128, 256]),
            "hidden_dim": tune.choice([128, 256, 512, 1024]),
            "dropout": tune.uniform(0.1, 0.5),
            "weight_decay": tune.loguniform(1e-6, 1e-2),
            "num_layers": tune.randint(2, 6),
            "optimizer": tune.choice(["adam", "adamw", "sgd"]),
        }

    def training_function(self, config: Dict[str, Any]):
        """Training function executed for each trial."""
        pass

    def run_search(
        self,
        num_samples: int = 50,
        max_epochs: int = 100,
        grace_period: int = 10
    ):
        """
        Run distributed hyperparameter search.
        Uses ASHA scheduler for early stopping.
        Uses Optuna for Bayesian optimization.
        """
        pass

    def get_best_config(self) -> Dict[str, Any]:
        """Return best hyperparameter configuration."""
        pass

    def get_analysis_df(self):
        """Return DataFrame with all trial results."""
        pass
```

### 4. Gradient Accumulation Trainer (Large Batch Training)
```python
class GradientAccumulationDDP(DDPTrainer):
    """
    DDP trainer with gradient accumulation for simulating larger batches.
    Effective batch = batch_size * world_size * accumulation_steps
    """
    def __init__(
        self,
        model: nn.Module,
        local_rank: int,
        world_size: int,
        accumulation_steps: int = 4
    ):
        super().__init__(model, local_rank, world_size)
        self.accumulation_steps = accumulation_steps

    def train_epoch(self, dataloader, optimizer, criterion):
        """Train with gradient accumulation."""
        pass

    def get_effective_batch_size(self, micro_batch_size: int) -> int:
        """Calculate effective global batch size."""
        return micro_batch_size * self.world_size * self.accumulation_steps

    def scale_learning_rate(self, base_lr: float, base_batch_size: int) -> float:
        """Apply linear learning rate scaling rule."""
        pass
```

### 5. Mixed Precision Distributed Training
```python
from torch.cuda.amp import autocast, GradScaler

class MixedPrecisionDDP(DDPTrainer):
    """
    DDP with automatic mixed precision (AMP) for 2x speedup.
    Uses FP16 for forward/backward, FP32 for weight updates.
    """
    def __init__(self, model: nn.Module, local_rank: int, world_size: int):
        super().__init__(model, local_rank, world_size)
        self.scaler = GradScaler()

    def train_step(self, data, target, optimizer, criterion):
        """Single training step with AMP."""
        pass

    def train_epoch(self, dataloader, optimizer, criterion):
        """Full epoch with mixed precision."""
        pass
```

### 6. Fault-Tolerant Checkpointing
```python
import os
from pathlib import Path
from typing import Optional

class DistributedCheckpointer:
    """
    Fault-tolerant checkpointing for distributed training.
    Handles save/load with proper synchronization across workers.
    """
    def __init__(
        self,
        checkpoint_dir: str,
        save_freq: int = 10,
        max_checkpoints: int = 5
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.save_freq = save_freq
        self.max_checkpoints = max_checkpoints

    def save(
        self,
        epoch: int,
        model: nn.Module,
        optimizer,
        scheduler,
        metrics: dict,
        rank: int
    ):
        """Save checkpoint (only from rank 0, but sync first)."""
        pass

    def load_latest(
        self,
        model: nn.Module,
        optimizer,
        scheduler,
        rank: int
    ) -> Optional[int]:
        """Load latest checkpoint and broadcast to all workers."""
        pass

    def cleanup_old_checkpoints(self):
        """Remove old checkpoints keeping only max_checkpoints."""
        pass
```

### 7. Distributed Metrics and Monitoring
```python
from prometheus_client import Counter, Histogram, Gauge
import time

class DistributedMetricsCollector:
    """
    Collect and aggregate metrics across distributed workers.
    Integrates with Prometheus for monitoring.
    """
    def __init__(self, rank: int, world_size: int):
        self.rank = rank
        self.world_size = world_size
        self.metrics = {}

    def log_batch_time(self, batch_time: float):
        """Log time for processing a batch."""
        pass

    def log_throughput(self, samples_per_second: float):
        """Log training throughput."""
        pass

    def log_gpu_utilization(self):
        """Log GPU memory and utilization."""
        pass

    def aggregate_metrics(self) -> dict:
        """All-reduce metrics across workers."""
        pass

    def export_prometheus(self) -> str:
        """Export metrics in Prometheus format."""
        pass
```

### 8. Communication Backend Utilities
```python
import torch.distributed as dist

class CommunicationUtils:
    """
    Utilities for distributed communication patterns.
    Handles all-reduce, broadcast, gather operations.
    """
    @staticmethod
    def all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
        """All-reduce tensor and compute mean."""
        pass

    @staticmethod
    def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
        """All-reduce tensor and compute sum."""
        pass

    @staticmethod
    def broadcast(tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Broadcast tensor from source rank."""
        pass

    @staticmethod
    def all_gather(tensor: torch.Tensor) -> list:
        """Gather tensors from all workers."""
        pass

    @staticmethod
    def barrier():
        """Synchronization barrier across all workers."""
        pass
```

## Project Structure

```
21_distributed_ml/
├── tests/
│   ├── __init__.py
│   ├── conftest.py                 # Fixtures for distributed testing
│   ├── test_ddp_trainer.py         # DDP trainer tests
│   ├── test_spark_processor.py     # PySpark tests
│   ├── test_ray_tuner.py           # Ray Tune tests
│   ├── test_gradient_accumulation.py
│   ├── test_mixed_precision.py
│   ├── test_checkpointing.py       # Fault tolerance tests
│   ├── test_communication.py       # Communication pattern tests
│   ├── test_integration.py         # End-to-end distributed tests
│   └── test_overfitting.py         # Distributed overfitting checks
├── src/
│   ├── __init__.py
│   ├── distributed/
│   │   ├── __init__.py
│   │   ├── ddp_trainer.py          # PyTorch DDP trainer
│   │   ├── gradient_accumulation.py # Large batch training
│   │   ├── mixed_precision.py      # AMP training
│   │   └── communication.py        # Communication utilities
│   ├── data/
│   │   ├── __init__.py
│   │   ├── spark_processor.py      # PySpark processing
│   │   ├── distributed_dataset.py  # Distributed PyTorch dataset
│   │   └── partitioning.py         # Data partitioning strategies
│   ├── tuning/
│   │   ├── __init__.py
│   │   └── ray_tuner.py            # Ray distributed tuning
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py              # High-level trainer
│   │   └── checkpointing.py        # Fault-tolerant checkpoints
│   ├── models/
│   │   ├── __init__.py
│   │   └── architectures.py        # Model definitions
│   └── monitoring/
│       ├── __init__.py
│       └── metrics.py              # Distributed metrics
├── configs/
│   ├── ddp_config.yaml             # DDP configuration
│   ├── spark_config.yaml           # Spark configuration
│   └── ray_config.yaml             # Ray Tune configuration
├── scripts/
│   ├── launch_ddp.py               # DDP launch script
│   ├── launch_spark.py             # Spark job launcher
│   └── run_tuning.py               # Hyperparameter tuning script
├── Dockerfile                       # Multi-stage build
├── docker-compose.yml              # Distributed deployment
├── requirements.txt
├── README.md
├── pytest.ini
└── main.py                         # Unified demo script
```

## Dependencies

```
# Distributed Training
torch>=2.0.0
torchvision>=0.15.0

# Big Data Processing
pyspark>=3.4.0
pyarrow>=12.0.0

# Distributed Hyperparameter Tuning
ray[tune]>=2.7.0
optuna>=3.3.0

# Monitoring
prometheus-client>=0.17.0
tensorboard>=2.14.0

# ML/Data
scikit-learn>=1.3.0
pandas>=2.0.0
numpy>=1.24.0

# Utilities
pyyaml>=6.0
tqdm>=4.65.0
joblib>=1.3.0

# Testing
pytest>=7.4.0
pytest-cov>=4.1.0
pytest-asyncio>=0.21.0
pytest-timeout>=2.2.0
```

## Workflow

### Phase 1: Setup & Infrastructure (Day 1)
1. **Create directory structure**
   - All directories per project structure above
   - Initialize all `__init__.py` files
   - Create requirements.txt

2. **Write conftest.py**
   - Mock distributed backend fixtures
   - Fake multi-process context managers
   - Sample datasets for testing

### Phase 2: Core Distributed Training (TDD) (Day 1-2)
3. **Write test_ddp_trainer.py FIRST**
   - Test process group initialization
   - Test model wrapping with DDP
   - Test distributed sampler creation
   - Test gradient synchronization
   - Test metric reduction

4. **Implement ddp_trainer.py**
   - DDPTrainer class
   - All methods to pass tests

5. **Write test_gradient_accumulation.py FIRST**
   - Test accumulation steps
   - Test effective batch size calculation
   - Test learning rate scaling

6. **Implement gradient_accumulation.py**

7. **Write test_mixed_precision.py FIRST**
   - Test autocast context
   - Test gradient scaling
   - Test loss scaling

8. **Implement mixed_precision.py**

### Phase 3: PySpark Integration (Day 2)
9. **Write test_spark_processor.py FIRST**
   - Test Spark session creation
   - Test data loading
   - Test distributed transformations
   - Test aggregations
   - Test train/test split

10. **Implement spark_processor.py**
    - SparkDataProcessor class
    - Feature engineering methods
    - Preprocessing pipeline

### Phase 4: Ray Tune Integration (Day 2-3)
11. **Write test_ray_tuner.py FIRST**
    - Test search space definition
    - Test trial execution
    - Test scheduler integration
    - Test best config retrieval

12. **Implement ray_tuner.py**
    - DistributedHyperparameterTuner class

### Phase 5: Fault Tolerance (Day 3)
13. **Write test_checkpointing.py FIRST**
    - Test checkpoint saving
    - Test checkpoint loading
    - Test old checkpoint cleanup
    - Test recovery from crash

14. **Implement checkpointing.py**

15. **Write test_communication.py FIRST**
    - Test all-reduce operations
    - Test broadcast
    - Test all-gather
    - Test barrier synchronization

16. **Implement communication.py**

### Phase 6: Integration & Demo (Day 3-4)
17. **Write test_integration.py**
    - End-to-end distributed training test
    - Spark to PyTorch pipeline test
    - Full hyperparameter tuning test

18. **Write test_overfitting.py**
    - Worker consistency tests
    - Learning rate scaling validation
    - Global vs local batch impact

19. **Create main.py**
    - Mode: spark-demo (PySpark processing)
    - Mode: ddp-demo (Multi-GPU training simulation)
    - Mode: tune-demo (Ray hyperparameter search)
    - Mode: full-demo (Complete pipeline)

20. **Create Docker configuration**
    - Dockerfile with Spark + PyTorch
    - docker-compose for distributed deployment

21. **Update README.md with results**

## Success Criteria

- [ ] 85+ tests passing
- [ ] 85%+ code coverage
- [ ] DDP trainer working (simulated multi-GPU)
- [ ] PySpark processing 1M+ rows efficiently
- [ ] Ray Tune finding optimal hyperparameters
- [ ] Fault-tolerant checkpointing
- [ ] Gradient synchronization verified
- [ ] Learning rate scaling validated
- [ ] Mixed precision training working
- [ ] Docker containerization complete
- [ ] Comprehensive documentation

## Test Categories

### Unit Tests (60+ tests)
```python
# test_ddp_trainer.py (~15 tests)
- test_process_group_initialization
- test_model_wrapping_with_ddp
- test_distributed_sampler_creation
- test_dataloader_creation
- test_train_epoch_runs
- test_gradient_synchronization
- test_metric_reduction_sum
- test_metric_reduction_mean
- test_device_assignment
- test_cleanup_process_group
- test_save_checkpoint_rank_zero_only
- test_load_checkpoint_broadcast
- test_epoch_sampler_shuffle
- test_model_forward_backward
- test_optimizer_step

# test_spark_processor.py (~12 tests)
- test_spark_session_creation
- test_load_parquet_data
- test_load_csv_data
- test_distributed_transformations
- test_aggregation_features
- test_window_functions
- test_standard_scaling
- test_missing_value_imputation
- test_stratified_split
- test_to_pytorch_conversion
- test_partition_count
- test_processing_stats

# test_ray_tuner.py (~10 tests)
- test_ray_initialization
- test_search_space_definition
- test_training_function_execution
- test_asha_scheduler_config
- test_optuna_search_integration
- test_run_search_completes
- test_get_best_config
- test_trial_results_dataframe
- test_resource_allocation
- test_early_stopping

# test_gradient_accumulation.py (~8 tests)
- test_accumulation_steps_config
- test_effective_batch_size_calculation
- test_learning_rate_scaling
- test_gradient_accumulation_training
- test_optimizer_step_frequency
- test_loss_scaling_for_accumulation
- test_gradient_norm_clipping
- test_mixed_precision_accumulation

# test_mixed_precision.py (~8 tests)
- test_grad_scaler_initialization
- test_autocast_forward_pass
- test_scaled_backward_pass
- test_scaler_step_update
- test_inf_gradient_handling
- test_dynamic_loss_scaling
- test_mixed_precision_training_loop
- test_precision_dtype_verification

# test_checkpointing.py (~10 tests)
- test_checkpoint_directory_creation
- test_save_checkpoint_content
- test_load_checkpoint_restores_state
- test_checkpoint_frequency
- test_max_checkpoints_cleanup
- test_latest_checkpoint_detection
- test_checkpoint_broadcast_to_workers
- test_optimizer_state_restoration
- test_scheduler_state_restoration
- test_resume_training_from_checkpoint

# test_communication.py (~8 tests)
- test_all_reduce_sum
- test_all_reduce_mean
- test_broadcast_from_rank_zero
- test_all_gather_tensors
- test_barrier_synchronization
- test_communication_with_different_dtypes
- test_communication_with_different_shapes
- test_error_handling_in_communication
```

### Integration Tests (15+ tests)
```python
# test_integration.py
- test_spark_to_pytorch_pipeline
- test_ddp_training_end_to_end
- test_checkpoint_recovery_integration
- test_hyperparameter_tuning_integration
- test_full_pipeline_with_evaluation
- test_distributed_evaluation
- test_model_export_after_training
- test_metrics_aggregation
- test_multi_epoch_training
- test_data_parallel_correctness
```

### Overfitting Prevention Tests (10+ tests)
```python
# test_overfitting.py
- test_all_workers_same_validation_metrics
- test_learning_rate_scaling_effect
- test_global_batch_size_impact
- test_gradient_sync_correctness
- test_train_test_gap_monitoring
- test_cv_variance_distributed
- test_no_data_leakage_across_workers
- test_deterministic_with_seed
- test_checkpoint_reproducibility
- test_distributed_vs_single_gpu_equivalence
```

## Example Usage

### DDP Training
```python
import torch.multiprocessing as mp
from src.distributed.ddp_trainer import DDPTrainer
from src.models.architectures import SimpleNet

def train_worker(rank, world_size):
    model = SimpleNet(input_dim=784, hidden_dim=256, output_dim=10)
    trainer = DDPTrainer(model, rank, world_size)

    train_loader = trainer.create_distributed_dataloader(train_dataset)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001 * world_size)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(100):
        train_loader.sampler.set_epoch(epoch)
        loss = trainer.train_epoch(train_loader, optimizer, criterion)

        if rank == 0:
            print(f"Epoch {epoch}: Loss = {loss:.4f}")

if __name__ == "__main__":
    world_size = torch.cuda.device_count() or 1
    mp.spawn(train_worker, args=(world_size,), nprocs=world_size)
```

### PySpark Processing
```python
from src.data.spark_processor import SparkDataProcessor

# Initialize with all CPU cores
processor = SparkDataProcessor(n_cores=24)

# Load and process data
df = processor.load_data("large_dataset.parquet")
df = processor.distributed_feature_engineering(df)
df = processor.distributed_preprocessing(df, feature_cols)

# Split for training
train_df, test_df = processor.stratified_train_test_split(df, "label")

# Convert to PyTorch
train_dataset = processor.to_pytorch_dataset(train_df, feature_cols, "label")

# Get stats
print(processor.get_stats())
```

### Ray Tune Hyperparameter Search
```python
from src.tuning.ray_tuner import DistributedHyperparameterTuner

tuner = DistributedHyperparameterTuner(num_gpus=1, num_cpus=24)

best_config = tuner.run_search(
    num_samples=50,
    max_epochs=100,
    grace_period=10
)

print(f"Best config: {best_config}")
print(tuner.get_analysis_df())
```

## Key Design Decisions

### 1. PyTorch DDP over Horovod
- Native PyTorch integration
- Better debugging support
- NCCL backend for NVIDIA GPUs
- Easier deployment

### 2. PySpark for Big Data
- Industry standard
- SQL-like API
- Native Python integration
- Handles billion-row datasets

### 3. Ray Tune for HPO
- Distributed by default
- ASHA early stopping
- Optuna Bayesian search
- Easy resource management

### 4. Mixed Precision Training
- 2x speedup on modern GPUs
- Automatic loss scaling
- No accuracy degradation
- Memory efficient

### 5. Fault-Tolerant Checkpoints
- Survive worker failures
- Resume from any point
- Automatic cleanup
- Broadcast to all workers

## Expected Results

| Metric | Target | Notes |
|--------|--------|-------|
| Training Speedup (simulated 4 GPU) | ~3.8x | Near-linear scaling |
| Spark Processing (1M rows) | < 30 sec | 24 core parallelism |
| GPU Utilization | > 85% | Efficient data loading |
| Gradient Sync Overhead | < 10% | NCCL optimization |
| Checkpoint Save Time | < 5 sec | Optimized serialization |
| HPO Trials (50 samples) | < 2 hours | ASHA early stopping |
| Test Coverage | 85%+ | Comprehensive TDD |

## Tips for Implementation

1. **Mock distributed backends in tests** - Don't require actual multi-GPU
2. **Use torch.multiprocessing.spawn** - For launching workers
3. **Set MASTER_ADDR and MASTER_PORT** - For process group initialization
4. **Use DistributedSampler.set_epoch()** - For proper shuffling
5. **Only log from rank 0** - Avoid duplicate outputs
6. **Barrier before checkpointing** - Ensure all workers synchronized
7. **Scale learning rate with world size** - Linear scaling rule
8. **Use pin_memory=True** - For faster CPU->GPU transfer
9. **Test with world_size=1 first** - Easier debugging
10. **Use persistent_workers** - Avoid dataloader restart overhead

## Reference

Check CLAUDE.md in the root directory for:
- Hardware optimization strategies (RTX 5080, Ultra 9 285K)
- TDD workflow requirements
- Overfitting prevention standards
- Bayesian optimization requirements

## Sources

- [PyTorch Distributed Overview](https://pytorch.org/docs/stable/distributed.html)
- [PyTorch DDP Tutorial](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [PySpark Documentation](https://spark.apache.org/docs/latest/api/python/)
- [Ray Tune Documentation](https://docs.ray.io/en/latest/tune/index.html)
- [NCCL Documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/)
- [Mixed Precision Training](https://pytorch.org/docs/stable/amp.html)
- [Linear Scaling Rule Paper](https://arxiv.org/abs/1706.02677)
