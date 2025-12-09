"""
Distributed metrics collection and monitoring.
Aggregates metrics across workers and supports Prometheus export.
"""

import time
from typing import Dict, Any, Optional, List
from collections import defaultdict

import torch
import torch.distributed as dist

try:
    from prometheus_client import Counter, Histogram, Gauge, generate_latest
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False


class DistributedMetricsCollector:
    """
    Collect and aggregate metrics across distributed workers.
    Supports Prometheus integration for monitoring.
    """

    def __init__(self, rank: int, world_size: int, enable_prometheus: bool = False):
        """
        Initialize metrics collector.

        Args:
            rank: Current worker rank
            world_size: Total number of workers
            enable_prometheus: Enable Prometheus metrics
        """
        self.rank = rank
        self.world_size = world_size
        self.metrics = defaultdict(list)
        self._start_time = time.time()
        self._batch_times = []
        self._throughputs = []

        # Prometheus metrics
        self.enable_prometheus = enable_prometheus and PROMETHEUS_AVAILABLE
        if self.enable_prometheus:
            self._init_prometheus_metrics()

    def _init_prometheus_metrics(self):
        """Initialize Prometheus metrics."""
        self.prom_train_loss = Gauge(
            'train_loss',
            'Training loss',
            ['rank']
        )
        self.prom_val_loss = Gauge(
            'val_loss',
            'Validation loss',
            ['rank']
        )
        self.prom_accuracy = Gauge(
            'accuracy',
            'Validation accuracy',
            ['rank']
        )
        self.prom_batch_time = Histogram(
            'batch_time_seconds',
            'Time per batch',
            ['rank'],
            buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
        )
        self.prom_throughput = Gauge(
            'throughput_samples_per_second',
            'Training throughput',
            ['rank']
        )
        self.prom_gpu_memory = Gauge(
            'gpu_memory_used_bytes',
            'GPU memory usage',
            ['rank', 'device']
        )

    def log_batch_time(self, batch_time: float):
        """
        Log time for processing a batch.

        Args:
            batch_time: Time in seconds
        """
        self._batch_times.append(batch_time)
        self.metrics['batch_time'].append(batch_time)

        if self.enable_prometheus:
            self.prom_batch_time.labels(rank=str(self.rank)).observe(batch_time)

    def log_throughput(self, samples_per_second: float):
        """
        Log training throughput.

        Args:
            samples_per_second: Training throughput
        """
        self._throughputs.append(samples_per_second)
        self.metrics['throughput'].append(samples_per_second)

        if self.enable_prometheus:
            self.prom_throughput.labels(rank=str(self.rank)).set(samples_per_second)

    def log_loss(self, loss: float, phase: str = 'train'):
        """
        Log loss value.

        Args:
            loss: Loss value
            phase: 'train' or 'val'
        """
        self.metrics[f'{phase}_loss'].append(loss)

        if self.enable_prometheus:
            if phase == 'train':
                self.prom_train_loss.labels(rank=str(self.rank)).set(loss)
            else:
                self.prom_val_loss.labels(rank=str(self.rank)).set(loss)

    def log_accuracy(self, accuracy: float):
        """
        Log accuracy value.

        Args:
            accuracy: Accuracy value
        """
        self.metrics['accuracy'].append(accuracy)

        if self.enable_prometheus:
            self.prom_accuracy.labels(rank=str(self.rank)).set(accuracy)

    def log_gpu_utilization(self):
        """Log GPU memory and utilization."""
        if not torch.cuda.is_available():
            return

        for i in range(torch.cuda.device_count()):
            memory_allocated = torch.cuda.memory_allocated(i)
            memory_reserved = torch.cuda.memory_reserved(i)

            self.metrics[f'gpu_{i}_memory_allocated'].append(memory_allocated)
            self.metrics[f'gpu_{i}_memory_reserved'].append(memory_reserved)

            if self.enable_prometheus:
                self.prom_gpu_memory.labels(
                    rank=str(self.rank),
                    device=str(i)
                ).set(memory_allocated)

    def aggregate_metrics(self) -> Dict[str, float]:
        """
        All-reduce metrics across workers.

        Returns:
            Dictionary of aggregated metrics
        """
        result = {}

        for key, values in self.metrics.items():
            if not values:
                continue

            avg_value = sum(values) / len(values)

            if dist.is_initialized():
                tensor = torch.tensor([avg_value])
                dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
                tensor /= self.world_size
                result[key] = tensor.item()
            else:
                result[key] = avg_value

        return result

    def get_local_metrics(self) -> Dict[str, float]:
        """
        Get metrics for local worker only.

        Returns:
            Dictionary of local metrics
        """
        result = {}
        for key, values in self.metrics.items():
            if values:
                result[key] = sum(values) / len(values)
        return result

    def get_summary(self) -> Dict[str, Any]:
        """
        Get summary of all metrics.

        Returns:
            Dictionary with metric summaries
        """
        elapsed_time = time.time() - self._start_time

        summary = {
            'rank': self.rank,
            'world_size': self.world_size,
            'elapsed_time': elapsed_time,
        }

        if self._batch_times:
            summary['avg_batch_time'] = sum(self._batch_times) / len(self._batch_times)
            summary['total_batches'] = len(self._batch_times)

        if self._throughputs:
            summary['avg_throughput'] = sum(self._throughputs) / len(self._throughputs)

        return summary

    def export_prometheus(self) -> str:
        """
        Export metrics in Prometheus format.

        Returns:
            Prometheus metrics string
        """
        if not self.enable_prometheus:
            return "Prometheus not enabled"

        return generate_latest().decode('utf-8')

    def reset(self):
        """Reset all metrics."""
        self.metrics.clear()
        self._batch_times.clear()
        self._throughputs.clear()
        self._start_time = time.time()


class TrainingMetrics:
    """
    Convenience class for tracking training metrics.
    """

    def __init__(self):
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []
        self.val_accuracies: List[float] = []
        self.learning_rates: List[float] = []
        self.epoch_times: List[float] = []

    def log_epoch(
        self,
        train_loss: float,
        val_loss: float,
        val_accuracy: float,
        lr: float,
        epoch_time: float
    ):
        """Log metrics for one epoch."""
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.val_accuracies.append(val_accuracy)
        self.learning_rates.append(lr)
        self.epoch_times.append(epoch_time)

    def get_best_epoch(self) -> int:
        """Get epoch with best validation loss."""
        if not self.val_losses:
            return 0
        return self.val_losses.index(min(self.val_losses))

    def get_summary(self) -> Dict[str, Any]:
        """Get training summary."""
        if not self.val_losses:
            return {}

        best_epoch = self.get_best_epoch()

        return {
            'total_epochs': len(self.train_losses),
            'best_epoch': best_epoch,
            'best_val_loss': self.val_losses[best_epoch],
            'best_val_accuracy': self.val_accuracies[best_epoch],
            'final_train_loss': self.train_losses[-1],
            'final_val_loss': self.val_losses[-1],
            'total_time': sum(self.epoch_times),
            'avg_epoch_time': sum(self.epoch_times) / len(self.epoch_times)
        }
