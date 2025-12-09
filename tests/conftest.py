"""
Pytest fixtures for distributed ML testing.
Provides mocks for distributed backends, sample datasets, and utilities.
"""

import os
import sys
import tempfile
import shutil
from typing import Generator, Tuple, Any, Optional
from unittest.mock import MagicMock, patch
from contextlib import contextmanager

import pytest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, TensorDataset

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


# =============================================================================
# Mock Distributed Backend
# =============================================================================

class MockDistributedBackend:
    """Mock distributed backend for testing without actual multi-GPU setup."""

    def __init__(self, world_size: int = 4, rank: int = 0):
        self.world_size = world_size
        self.rank = rank
        self.is_initialized = False
        self._tensors_sent = []
        self._barrier_count = 0

    def init_process_group(self, backend: str = "nccl", **kwargs):
        """Mock process group initialization."""
        self.is_initialized = True
        self.backend = backend

    def destroy_process_group(self):
        """Mock process group destruction."""
        self.is_initialized = False

    def get_rank(self) -> int:
        return self.rank

    def get_world_size(self) -> int:
        return self.world_size

    def is_initialized_check(self) -> bool:
        return self.is_initialized

    def barrier(self):
        """Mock barrier synchronization."""
        self._barrier_count += 1

    def all_reduce(self, tensor: torch.Tensor, op=None) -> torch.Tensor:
        """Mock all-reduce operation (simulates sum across workers)."""
        self._tensors_sent.append(tensor.clone())
        # Simulate sum across world_size workers
        return tensor * self.world_size

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Mock broadcast operation."""
        return tensor

    def all_gather(self, tensor_list: list, tensor: torch.Tensor):
        """Mock all-gather operation."""
        for i in range(len(tensor_list)):
            tensor_list[i] = tensor.clone()


@pytest.fixture
def mock_dist_backend():
    """Fixture providing mock distributed backend."""
    return MockDistributedBackend(world_size=4, rank=0)


@pytest.fixture
def mock_distributed():
    """Fixture that patches torch.distributed with mock implementation."""
    mock_backend = MockDistributedBackend(world_size=4, rank=0)

    with patch('torch.distributed.init_process_group', mock_backend.init_process_group):
        with patch('torch.distributed.destroy_process_group', mock_backend.destroy_process_group):
            with patch('torch.distributed.get_rank', mock_backend.get_rank):
                with patch('torch.distributed.get_world_size', mock_backend.get_world_size):
                    with patch('torch.distributed.is_initialized', mock_backend.is_initialized_check):
                        with patch('torch.distributed.barrier', mock_backend.barrier):
                            with patch('torch.distributed.all_reduce', mock_backend.all_reduce):
                                with patch('torch.distributed.broadcast', mock_backend.broadcast):
                                    yield mock_backend


@pytest.fixture
def mock_single_process():
    """Fixture for single-process testing with all distributed functions mocked."""
    with patch('torch.distributed.init_process_group'):
        with patch('torch.distributed.destroy_process_group'):
            with patch('torch.distributed.is_initialized', return_value=False):
                with patch('torch.distributed.get_world_size', return_value=1):
                    with patch('torch.distributed.get_rank', return_value=0):
                        with patch('torch.cuda.is_available', return_value=False):
                            yield


# =============================================================================
# Sample Datasets
# =============================================================================

@pytest.fixture
def sample_classification_data() -> Tuple[np.ndarray, np.ndarray]:
    """Generate sample classification data."""
    np.random.seed(42)
    n_samples = 1000
    n_features = 20
    n_classes = 5

    X = np.random.randn(n_samples, n_features).astype(np.float32)
    y = np.random.randint(0, n_classes, n_samples)

    return X, y


@pytest.fixture
def sample_regression_data() -> Tuple[np.ndarray, np.ndarray]:
    """Generate sample regression data."""
    np.random.seed(42)
    n_samples = 1000
    n_features = 10

    X = np.random.randn(n_samples, n_features).astype(np.float32)
    # Linear combination with noise
    weights = np.random.randn(n_features)
    y = X @ weights + np.random.randn(n_samples) * 0.1

    return X, y.astype(np.float32)


@pytest.fixture
def sample_torch_dataset(sample_classification_data) -> TensorDataset:
    """Convert sample data to PyTorch TensorDataset."""
    X, y = sample_classification_data
    X_tensor = torch.from_numpy(X)
    y_tensor = torch.from_numpy(y).long()
    return TensorDataset(X_tensor, y_tensor)


@pytest.fixture
def sample_pandas_df() -> pd.DataFrame:
    """Generate sample pandas DataFrame for Spark testing."""
    np.random.seed(42)
    n_samples = 10000

    df = pd.DataFrame({
        'id': range(n_samples),
        'feature_1': np.random.randn(n_samples),
        'feature_2': np.random.randn(n_samples),
        'feature_3': np.random.uniform(0, 100, n_samples),
        'category': np.random.choice(['A', 'B', 'C'], n_samples),
        'label': np.random.randint(0, 2, n_samples)
    })

    return df


@pytest.fixture
def large_pandas_df() -> pd.DataFrame:
    """Generate larger pandas DataFrame for scale testing."""
    np.random.seed(42)
    n_samples = 100000

    df = pd.DataFrame({
        'id': range(n_samples),
        'feature_1': np.random.randn(n_samples),
        'feature_2': np.random.randn(n_samples),
        'feature_3': np.random.uniform(0, 100, n_samples),
        'feature_4': np.random.exponential(2, n_samples),
        'feature_5': np.random.poisson(5, n_samples),
        'category_1': np.random.choice(['A', 'B', 'C', 'D'], n_samples),
        'category_2': np.random.choice(['X', 'Y'], n_samples),
        'label': np.random.randint(0, 3, n_samples)
    })

    return df


# =============================================================================
# Model Fixtures
# =============================================================================

@pytest.fixture
def simple_model() -> nn.Module:
    """Simple model for testing."""
    from models.architectures import SimpleNet
    return SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)


@pytest.fixture
def deep_model() -> nn.Module:
    """Deeper model for testing."""
    from models.architectures import DeepNet
    return DeepNet(input_dim=20, hidden_dim=128, output_dim=5, num_blocks=2)


@pytest.fixture
def model_with_state() -> Tuple[nn.Module, torch.optim.Optimizer]:
    """Model with optimizer for checkpoint testing."""
    from models.architectures import SimpleNet
    model = SimpleNet(input_dim=20, hidden_dim=64, output_dim=5, num_layers=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Perform a few training steps to create state
    dummy_input = torch.randn(32, 20)
    dummy_target = torch.randint(0, 5, (32,))

    for _ in range(5):
        optimizer.zero_grad()
        output = model(dummy_input)
        loss = nn.CrossEntropyLoss()(output, dummy_target)
        loss.backward()
        optimizer.step()

    return model, optimizer


# =============================================================================
# Temporary Directory Fixtures
# =============================================================================

@pytest.fixture
def temp_dir() -> Generator[str, None, None]:
    """Create temporary directory for testing."""
    tmpdir = tempfile.mkdtemp()
    yield tmpdir
    shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.fixture
def checkpoint_dir(temp_dir) -> str:
    """Create checkpoint directory within temp dir."""
    ckpt_dir = os.path.join(temp_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    return ckpt_dir


@pytest.fixture
def data_dir(temp_dir) -> str:
    """Create data directory within temp dir."""
    data_path = os.path.join(temp_dir, "data")
    os.makedirs(data_path, exist_ok=True)
    return data_path


# =============================================================================
# Spark Fixtures
# =============================================================================

@pytest.fixture(scope="module")
def spark_session():
    """Create SparkSession for testing (module-scoped for efficiency)."""
    try:
        from pyspark.sql import SparkSession

        spark = SparkSession.builder \
            .appName("DistributedML_Test") \
            .master("local[2]") \
            .config("spark.driver.memory", "2g") \
            .config("spark.sql.shuffle.partitions", "4") \
            .config("spark.ui.enabled", "false") \
            .getOrCreate()

        yield spark
        spark.stop()
    except ImportError:
        pytest.skip("PySpark not available")


@pytest.fixture
def spark_df(spark_session, sample_pandas_df):
    """Convert pandas DataFrame to Spark DataFrame."""
    return spark_session.createDataFrame(sample_pandas_df)


# =============================================================================
# Ray Fixtures
# =============================================================================

@pytest.fixture
def ray_initialized():
    """Initialize Ray for testing (auto-cleanup)."""
    try:
        import ray

        if ray.is_initialized():
            ray.shutdown()

        ray.init(
            num_cpus=2,
            num_gpus=0,
            include_dashboard=False,
            ignore_reinit_error=True
        )

        yield ray

        ray.shutdown()
    except ImportError:
        pytest.skip("Ray not available")


# =============================================================================
# Device Fixtures
# =============================================================================

@pytest.fixture
def device() -> torch.device:
    """Get appropriate device for testing."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def cuda_available() -> bool:
    """Check if CUDA is available."""
    return torch.cuda.is_available()


# =============================================================================
# Environment Fixtures
# =============================================================================

@pytest.fixture
def ddp_env_vars():
    """Set up environment variables for DDP testing."""
    original_env = {
        'MASTER_ADDR': os.environ.get('MASTER_ADDR'),
        'MASTER_PORT': os.environ.get('MASTER_PORT'),
        'WORLD_SIZE': os.environ.get('WORLD_SIZE'),
        'RANK': os.environ.get('RANK'),
        'LOCAL_RANK': os.environ.get('LOCAL_RANK'),
    }

    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '29500'
    os.environ['WORLD_SIZE'] = '1'
    os.environ['RANK'] = '0'
    os.environ['LOCAL_RANK'] = '0'

    yield

    # Restore original environment
    for key, value in original_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


# =============================================================================
# Utility Functions
# =============================================================================

@contextmanager
def mock_cuda_available(available: bool = True):
    """Context manager to mock CUDA availability."""
    with patch('torch.cuda.is_available', return_value=available):
        with patch('torch.cuda.device_count', return_value=1 if available else 0):
            yield


def create_dummy_checkpoint(path: str, epoch: int = 10):
    """Create a dummy checkpoint file for testing."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': {'dummy': torch.randn(10)},
        'optimizer_state_dict': {'state': {}, 'param_groups': [{'lr': 0.001}]},
        'metrics': {'loss': 0.5, 'accuracy': 0.85}
    }
    torch.save(checkpoint, path)
    return checkpoint


def compare_model_params(model1: nn.Module, model2: nn.Module) -> bool:
    """Compare parameters of two models."""
    for p1, p2 in zip(model1.parameters(), model2.parameters()):
        if not torch.allclose(p1, p2):
            return False
    return True


# =============================================================================
# Markers
# =============================================================================

def pytest_configure(config):
    """Configure custom markers."""
    config.addinivalue_line("markers", "slow: marks tests as slow")
    config.addinivalue_line("markers", "integration: marks tests as integration tests")
    config.addinivalue_line("markers", "distributed: marks tests requiring distributed setup")
    config.addinivalue_line("markers", "spark: marks tests requiring PySpark")
    config.addinivalue_line("markers", "ray: marks tests requiring Ray")
    config.addinivalue_line("markers", "gpu: marks tests requiring GPU")
