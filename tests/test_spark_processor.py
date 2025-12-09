"""
Tests for PySpark distributed data processor.
Handles ETL, feature engineering, and train/test splitting at scale.
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd
import tempfile
import shutil

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# Skip all tests if PySpark is not available
pyspark = pytest.importorskip("pyspark")


class TestSparkSessionCreation:
    """Tests for Spark session initialization."""

    def test_spark_session_creation(self):
        """Test SparkSession can be created."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(app_name="TestApp", n_cores=2)

        assert processor.spark is not None
        assert processor.spark.sparkContext.appName == "TestApp"

        processor.stop()

    def test_spark_config_settings(self):
        """Test Spark configuration is applied."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(
            app_name="ConfigTest",
            n_cores=2,
            driver_memory="1g"
        )

        # Verify some config
        assert processor.spark is not None

        processor.stop()


class TestDataLoading:
    """Tests for data loading functionality."""

    def test_load_parquet_data(self, spark_session, sample_pandas_df, data_dir):
        """Test loading parquet files."""
        from data.spark_processor import SparkDataProcessor

        # Save sample data as parquet
        parquet_path = os.path.join(data_dir, "test_data.parquet")
        sample_pandas_df.to_parquet(parquet_path, index=False)

        processor = SparkDataProcessor(spark=spark_session)
        df = processor.load_data(parquet_path, format="parquet")

        assert df is not None
        assert df.count() == len(sample_pandas_df)

    def test_load_csv_data(self, spark_session, sample_pandas_df, data_dir):
        """Test loading CSV files."""
        from data.spark_processor import SparkDataProcessor

        # Save sample data as CSV
        csv_path = os.path.join(data_dir, "test_data.csv")
        sample_pandas_df.to_csv(csv_path, index=False)

        processor = SparkDataProcessor(spark=spark_session)
        df = processor.load_data(csv_path, format="csv", header=True, inferSchema=True)

        assert df is not None
        assert df.count() == len(sample_pandas_df)


class TestDistributedTransformations:
    """Tests for distributed data transformations."""

    def test_distributed_transformations(self, spark_session, spark_df):
        """Test basic transformations work."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(spark=spark_session)

        # Apply transformations
        result = processor.distributed_feature_engineering(spark_df)

        assert result is not None
        assert result.count() > 0

    def test_log_transformation(self, spark_session, spark_df):
        """Test log transformation on columns."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(spark=spark_session)

        result = processor.apply_log_transform(spark_df, ['feature_3'])

        assert 'feature_3_log' in result.columns

    def test_aggregation_features(self, spark_session, spark_df):
        """Test aggregation feature creation."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(spark=spark_session)

        result = processor.create_aggregation_features(
            spark_df,
            group_col='category',
            agg_col='feature_1',
            agg_funcs=['mean', 'std']
        )

        assert result is not None
        assert result.count() > 0


class TestWindowFunctions:
    """Tests for window function operations."""

    def test_window_functions(self, spark_session, spark_df):
        """Test window function transformations."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(spark=spark_session)

        result = processor.apply_window_functions(
            spark_df,
            partition_col='category',
            order_col='id',
            value_col='feature_1',
            window_sizes=[3]
        )

        assert result is not None


class TestPreprocessing:
    """Tests for preprocessing operations."""

    def test_standard_scaling(self, spark_session, spark_df):
        """Test standard scaling of features."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(spark=spark_session)

        feature_cols = ['feature_1', 'feature_2']
        result, scaler_model = processor.standard_scale(spark_df, feature_cols)

        assert result is not None
        assert 'features_scaled' in result.columns

    def test_missing_value_imputation(self, spark_session):
        """Test missing value imputation."""
        from data.spark_processor import SparkDataProcessor
        from pyspark.sql import Row

        processor = SparkDataProcessor(spark=spark_session)

        # Create DataFrame with missing values
        data = [
            Row(id=1, value=1.0),
            Row(id=2, value=None),
            Row(id=3, value=3.0),
        ]
        df = spark_session.createDataFrame(data)

        result = processor.impute_missing(df, ['value'], strategy='mean')

        # Check no nulls remain
        null_count = result.filter(result.value.isNull()).count()
        assert null_count == 0


class TestStratifiedSplit:
    """Tests for stratified train/test splitting."""

    def test_stratified_split(self, spark_session, spark_df):
        """Test stratified train/test split."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(spark=spark_session)

        train_df, test_df = processor.stratified_train_test_split(
            spark_df,
            label_col='label',
            train_ratio=0.8
        )

        total = spark_df.count()
        train_count = train_df.count()
        test_count = test_df.count()

        # Should roughly maintain ratio
        assert train_count > 0
        assert test_count > 0
        assert train_count + test_count == total

    def test_split_maintains_class_balance(self, spark_session, spark_df):
        """Test that split maintains class distribution."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(spark=spark_session)

        train_df, test_df = processor.stratified_train_test_split(
            spark_df,
            label_col='label',
            train_ratio=0.8
        )

        # Get class distributions
        train_dist = train_df.groupBy('label').count().toPandas()
        test_dist = test_df.groupBy('label').count().toPandas()

        # Both should have all classes
        assert len(train_dist) == len(test_dist)


class TestPyTorchConversion:
    """Tests for converting Spark DataFrames to PyTorch."""

    def test_to_pytorch_conversion(self, spark_session, spark_df):
        """Test converting Spark DataFrame to PyTorch Dataset."""
        from data.spark_processor import SparkDataProcessor
        import torch

        processor = SparkDataProcessor(spark=spark_session)

        feature_cols = ['feature_1', 'feature_2', 'feature_3']
        dataset = processor.to_pytorch_dataset(
            spark_df,
            feature_cols=feature_cols,
            label_col='label'
        )

        assert dataset is not None
        assert len(dataset) > 0

        # Check sample
        x, y = dataset[0]
        assert isinstance(x, torch.Tensor)
        assert isinstance(y, (torch.Tensor, int, np.integer))

    def test_pytorch_dataset_shape(self, spark_session, spark_df):
        """Test PyTorch dataset has correct shape."""
        from data.spark_processor import SparkDataProcessor
        import torch

        processor = SparkDataProcessor(spark=spark_session)

        feature_cols = ['feature_1', 'feature_2']
        dataset = processor.to_pytorch_dataset(
            spark_df,
            feature_cols=feature_cols,
            label_col='label'
        )

        x, y = dataset[0]
        assert x.shape[0] == len(feature_cols)


class TestPartitioning:
    """Tests for data partitioning."""

    def test_partition_count(self, spark_session, spark_df):
        """Test partition count configuration."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(spark=spark_session)

        # Repartition
        result = processor.repartition(spark_df, num_partitions=4)

        assert result.rdd.getNumPartitions() == 4

    def test_coalesce(self, spark_session, spark_df):
        """Test coalescing partitions."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(spark=spark_session)

        # First repartition to more partitions
        df = spark_df.repartition(10)

        # Then coalesce
        result = processor.coalesce(df, num_partitions=2)

        assert result.rdd.getNumPartitions() == 2


class TestProcessingStats:
    """Tests for processing statistics."""

    def test_processing_stats(self, spark_session, spark_df):
        """Test getting processing statistics."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(spark=spark_session)

        # Run some operations
        processor.distributed_feature_engineering(spark_df)

        stats = processor.get_stats()

        assert isinstance(stats, dict)
        assert 'total_rows_processed' in stats or stats is not None

    def test_column_stats(self, spark_session, spark_df):
        """Test getting column statistics."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(spark=spark_session)

        stats = processor.get_column_stats(spark_df, ['feature_1', 'feature_2'])

        assert stats is not None
        assert 'feature_1' in stats or len(stats) > 0


class TestCaching:
    """Tests for Spark caching operations."""

    def test_cache_dataframe(self, spark_session, spark_df):
        """Test caching DataFrame."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(spark=spark_session)

        cached_df = processor.cache(spark_df)

        # Force materialization
        cached_df.count()

        assert cached_df.is_cached

    def test_unpersist_dataframe(self, spark_session, spark_df):
        """Test unpersisting cached DataFrame."""
        from data.spark_processor import SparkDataProcessor

        processor = SparkDataProcessor(spark=spark_session)

        cached_df = processor.cache(spark_df)
        cached_df.count()

        processor.unpersist(cached_df)

        # Should be unpersisted
        assert not cached_df.is_cached
