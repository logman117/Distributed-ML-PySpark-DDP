"""
Distributed data processing with PySpark.
Handles ETL, feature engineering, and train/test splitting at scale.
"""

from typing import List, Tuple, Optional, Dict, Any
import numpy as np

try:
    from pyspark.sql import SparkSession, DataFrame
    from pyspark.sql import functions as F
    from pyspark.sql.window import Window
    from pyspark.ml.feature import VectorAssembler, StandardScaler, StandardScalerModel
    from pyspark.ml.feature import Imputer
    PYSPARK_AVAILABLE = True
except ImportError:
    PYSPARK_AVAILABLE = False

import torch
from torch.utils.data import Dataset


class SparkDataProcessor:
    """
    Distributed data processing with PySpark.
    Handles ETL, feature engineering, and train/test splitting at scale.
    """

    def __init__(
        self,
        app_name: str = "DistributedML",
        n_cores: int = 24,
        driver_memory: str = "16g",
        spark: Optional['SparkSession'] = None
    ):
        """
        Initialize Spark processor.

        Args:
            app_name: Spark application name
            n_cores: Number of CPU cores to use
            driver_memory: Driver memory allocation
            spark: Existing SparkSession (optional)
        """
        if not PYSPARK_AVAILABLE:
            raise ImportError("PySpark is required for SparkDataProcessor")

        self._stats = {
            'total_rows_processed': 0,
            'operations': []
        }

        if spark is not None:
            self.spark = spark
        else:
            self.spark = SparkSession.builder \
                .appName(app_name) \
                .config("spark.driver.cores", str(n_cores)) \
                .config("spark.driver.memory", driver_memory) \
                .config("spark.sql.shuffle.partitions", "200") \
                .config("spark.sql.adaptive.enabled", "true") \
                .config("spark.ui.enabled", "false") \
                .master(f"local[{n_cores}]") \
                .getOrCreate()

    def load_data(
        self,
        path: str,
        format: str = "parquet",
        **kwargs
    ) -> 'DataFrame':
        """
        Load data with automatic partitioning.

        Args:
            path: Path to data file or directory
            format: Data format (parquet, csv, json)
            **kwargs: Additional options for data reader

        Returns:
            Spark DataFrame
        """
        reader = self.spark.read.format(format)

        for key, value in kwargs.items():
            reader = reader.option(key, value)

        df = reader.load(path)

        self._stats['total_rows_processed'] += df.count()
        self._stats['operations'].append(f"load_{format}")

        return df

    def distributed_feature_engineering(self, df: 'DataFrame') -> 'DataFrame':
        """
        Apply transformations in distributed manner.

        Args:
            df: Input DataFrame

        Returns:
            Transformed DataFrame
        """
        # Get numeric columns
        numeric_cols = [f.name for f in df.schema.fields
                        if str(f.dataType) in ['DoubleType()', 'FloatType()', 'IntegerType()', 'LongType()']]

        result = df

        # Add basic statistical features for numeric columns
        for col in numeric_cols[:5]:  # Limit to first 5 to avoid explosion
            result = result.withColumn(f"{col}_squared", F.col(col) ** 2)

        self._stats['operations'].append("feature_engineering")

        return result

    def apply_log_transform(
        self,
        df: 'DataFrame',
        columns: List[str]
    ) -> 'DataFrame':
        """
        Apply log transformation to specified columns.

        Args:
            df: Input DataFrame
            columns: Columns to transform

        Returns:
            DataFrame with log-transformed columns
        """
        result = df

        for col in columns:
            # Add small epsilon to avoid log(0)
            result = result.withColumn(
                f"{col}_log",
                F.log1p(F.abs(F.col(col)))
            )

        return result

    def create_aggregation_features(
        self,
        df: 'DataFrame',
        group_col: str,
        agg_col: str,
        agg_funcs: List[str] = ['mean', 'std', 'min', 'max']
    ) -> 'DataFrame':
        """
        Create aggregation features by group.

        Args:
            df: Input DataFrame
            group_col: Column to group by
            agg_col: Column to aggregate
            agg_funcs: Aggregation functions to apply

        Returns:
            DataFrame with aggregation features
        """
        agg_exprs = []
        for func in agg_funcs:
            if func == 'mean':
                agg_exprs.append(F.avg(agg_col).alias(f"{agg_col}_{group_col}_mean"))
            elif func == 'std':
                agg_exprs.append(F.stddev(agg_col).alias(f"{agg_col}_{group_col}_std"))
            elif func == 'min':
                agg_exprs.append(F.min(agg_col).alias(f"{agg_col}_{group_col}_min"))
            elif func == 'max':
                agg_exprs.append(F.max(agg_col).alias(f"{agg_col}_{group_col}_max"))
            elif func == 'count':
                agg_exprs.append(F.count(agg_col).alias(f"{agg_col}_{group_col}_count"))

        agg_df = df.groupBy(group_col).agg(*agg_exprs)

        # Join back to original
        result = df.join(agg_df, on=group_col, how='left')

        return result

    def apply_window_functions(
        self,
        df: 'DataFrame',
        partition_col: str,
        order_col: str,
        value_col: str,
        window_sizes: List[int] = [3, 7, 14]
    ) -> 'DataFrame':
        """
        Apply window function transformations.

        Args:
            df: Input DataFrame
            partition_col: Column to partition by
            order_col: Column to order by
            value_col: Column to compute windows on
            window_sizes: Window sizes for rolling calculations

        Returns:
            DataFrame with window features
        """
        result = df

        for window_size in window_sizes:
            window_spec = Window.partitionBy(partition_col) \
                .orderBy(order_col) \
                .rowsBetween(-window_size + 1, 0)

            result = result.withColumn(
                f"{value_col}_rolling_mean_{window_size}",
                F.avg(F.col(value_col)).over(window_spec)
            )

            result = result.withColumn(
                f"{value_col}_rolling_std_{window_size}",
                F.stddev(F.col(value_col)).over(window_spec)
            )

        return result

    def distributed_preprocessing(
        self,
        df: 'DataFrame',
        feature_cols: List[str]
    ) -> 'DataFrame':
        """
        Distributed preprocessing pipeline.

        Args:
            df: Input DataFrame
            feature_cols: Feature columns to preprocess

        Returns:
            Preprocessed DataFrame
        """
        # Fill nulls with median for numeric columns
        for col in feature_cols:
            median_val = df.approxQuantile(col, [0.5], 0.01)[0]
            df = df.fillna({col: median_val})

        return df

    def standard_scale(
        self,
        df: 'DataFrame',
        feature_cols: List[str],
        output_col: str = "features_scaled"
    ) -> Tuple['DataFrame', 'StandardScalerModel']:
        """
        Apply standard scaling across partitions.

        Args:
            df: Input DataFrame
            feature_cols: Columns to scale
            output_col: Name for scaled feature vector

        Returns:
            Tuple of (scaled DataFrame, fitted scaler model)
        """
        # Assemble features into vector
        assembler = VectorAssembler(
            inputCols=feature_cols,
            outputCol="features_assembled"
        )
        df_assembled = assembler.transform(df)

        # Scale
        scaler = StandardScaler(
            inputCol="features_assembled",
            outputCol=output_col,
            withStd=True,
            withMean=True
        )
        scaler_model = scaler.fit(df_assembled)
        df_scaled = scaler_model.transform(df_assembled)

        return df_scaled, scaler_model

    def impute_missing(
        self,
        df: 'DataFrame',
        columns: List[str],
        strategy: str = 'mean'
    ) -> 'DataFrame':
        """
        Impute missing values.

        Args:
            df: Input DataFrame
            columns: Columns to impute
            strategy: Imputation strategy ('mean', 'median', 'mode')

        Returns:
            DataFrame with imputed values
        """
        imputer = Imputer(
            inputCols=columns,
            outputCols=columns,
            strategy=strategy
        )

        model = imputer.fit(df)
        return model.transform(df)

    def stratified_train_test_split(
        self,
        df: 'DataFrame',
        label_col: str,
        train_ratio: float = 0.8,
        seed: int = 42
    ) -> Tuple['DataFrame', 'DataFrame']:
        """
        Distributed stratified split maintaining class balance.

        Args:
            df: Input DataFrame
            label_col: Label column for stratification
            train_ratio: Ratio for training set
            seed: Random seed

        Returns:
            Tuple of (train DataFrame, test DataFrame)
        """
        # Get unique labels
        labels = df.select(label_col).distinct().collect()

        train_dfs = []
        test_dfs = []

        for row in labels:
            label = row[label_col]
            label_df = df.filter(F.col(label_col) == label)

            # Split this label
            train_df, test_df = label_df.randomSplit(
                [train_ratio, 1 - train_ratio],
                seed=seed
            )

            train_dfs.append(train_df)
            test_dfs.append(test_df)

        # Union all splits
        train_result = train_dfs[0]
        test_result = test_dfs[0]

        for i in range(1, len(train_dfs)):
            train_result = train_result.union(train_dfs[i])
            test_result = test_result.union(test_dfs[i])

        return train_result, test_result

    def to_pytorch_dataset(
        self,
        df: 'DataFrame',
        feature_cols: List[str],
        label_col: str
    ) -> Dataset:
        """
        Convert Spark DataFrame to PyTorch Dataset.

        Args:
            df: Input DataFrame
            feature_cols: Feature column names
            label_col: Label column name

        Returns:
            PyTorch Dataset
        """
        # Collect to driver (be careful with large datasets)
        pandas_df = df.select(feature_cols + [label_col]).toPandas()

        X = pandas_df[feature_cols].values.astype(np.float32)
        y = pandas_df[label_col].values

        return SparkToPyTorchDataset(X, y)

    def repartition(self, df: 'DataFrame', num_partitions: int) -> 'DataFrame':
        """
        Repartition DataFrame.

        Args:
            df: Input DataFrame
            num_partitions: Number of partitions

        Returns:
            Repartitioned DataFrame
        """
        return df.repartition(num_partitions)

    def coalesce(self, df: 'DataFrame', num_partitions: int) -> 'DataFrame':
        """
        Coalesce DataFrame partitions.

        Args:
            df: Input DataFrame
            num_partitions: Target number of partitions

        Returns:
            Coalesced DataFrame
        """
        return df.coalesce(num_partitions)

    def cache(self, df: 'DataFrame') -> 'DataFrame':
        """
        Cache DataFrame in memory.

        Args:
            df: DataFrame to cache

        Returns:
            Cached DataFrame
        """
        return df.cache()

    def unpersist(self, df: 'DataFrame'):
        """
        Unpersist cached DataFrame.

        Args:
            df: DataFrame to unpersist
        """
        df.unpersist()

    def get_stats(self) -> Dict[str, Any]:
        """
        Return processing statistics.

        Returns:
            Dictionary of statistics
        """
        return self._stats.copy()

    def get_column_stats(
        self,
        df: 'DataFrame',
        columns: List[str]
    ) -> Dict[str, Dict[str, float]]:
        """
        Get statistics for specified columns.

        Args:
            df: Input DataFrame
            columns: Columns to analyze

        Returns:
            Dictionary of column statistics
        """
        stats = {}

        for col in columns:
            summary = df.select(col).summary("count", "mean", "stddev", "min", "max")
            summary_dict = {row['summary']: row[col] for row in summary.collect()}
            stats[col] = summary_dict

        return stats

    def stop(self):
        """Stop the Spark session."""
        if self.spark is not None:
            self.spark.stop()


class SparkToPyTorchDataset(Dataset):
    """PyTorch Dataset created from Spark DataFrame."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        Initialize dataset.

        Args:
            X: Feature array
            y: Label array
        """
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]
