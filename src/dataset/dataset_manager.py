"""Dataset management and utilities."""

import pandas as pd
import json
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from sklearn.model_selection import train_test_split
import hashlib


class DatasetManager:
    """Manager for evaluation datasets."""
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize dataset manager.
        
        Args:
            data_dir: Directory for dataset storage
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (self.data_dir / "raw").mkdir(exist_ok=True)
        (self.data_dir / "labeled").mkdir(exist_ok=True)
        (self.data_dir / "benchmark").mkdir(exist_ok=True)
    
    def load_dataset(
        self,
        filepath: str,
        format: str = "auto"
    ) -> pd.DataFrame:
        """
        Load dataset from file.
        
        Args:
            filepath: Path to dataset file
            format: File format ('csv', 'json', 'excel', or 'auto')
            
        Returns:
            DataFrame with dataset
        """
        path = Path(filepath)
        
        if format == "auto":
            format = path.suffix[1:]  # Remove leading dot
        
        if format == "csv":
            return pd.read_csv(filepath)
        elif format == "json":
            return pd.read_json(filepath)
        elif format in ["xlsx", "excel"]:
            return pd.read_excel(filepath)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def save_dataset(
        self,
        data: pd.DataFrame,
        filepath: str,
        format: str = "csv"
    ) -> None:
        """
        Save dataset to file.
        
        Args:
            data: DataFrame to save
            filepath: Output file path
            format: Output format
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "csv":
            data.to_csv(filepath, index=False)
        elif format == "json":
            data.to_json(filepath, orient="records", indent=2)
        elif format in ["xlsx", "excel"]:
            data.to_excel(filepath, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        print(f"Dataset saved to {filepath}")
    
    def validate_dataset(
        self,
        data: pd.DataFrame,
        required_columns: Optional[List[str]] = None
    ) -> Tuple[bool, List[str]]:
        """
        Validate dataset structure.
        
        Args:
            data: DataFrame to validate
            required_columns: List of required column names
            
        Returns:
            Tuple of (is_valid, list of errors)
        """
        errors = []
        
        # Check if DataFrame is empty
        if data.empty:
            errors.append("Dataset is empty")
        
        # Check required columns
        if required_columns:
            missing_cols = set(required_columns) - set(data.columns)
            if missing_cols:
                errors.append(f"Missing required columns: {missing_cols}")
        
        # Check for null values
        null_counts = data.isnull().sum()
        cols_with_nulls = null_counts[null_counts > 0]
        if not cols_with_nulls.empty:
            errors.append(f"Columns with null values: {cols_with_nulls.to_dict()}")
        
        is_valid = len(errors) == 0
        return is_valid, errors
    
    def split_dataset(
        self,
        data: pd.DataFrame,
        test_size: float = 0.2,
        val_size: float = 0.1,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split dataset into train/val/test sets.
        
        Args:
            data: DataFrame to split
            test_size: Proportion for test set
            val_size: Proportion for validation set
            random_state: Random seed
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        # First split: train+val vs test
        train_val, test = train_test_split(
            data,
            test_size=test_size,
            random_state=random_state
        )
        
        # Second split: train vs val
        val_proportion = val_size / (1 - test_size)
        train, val = train_test_split(
            train_val,
            test_size=val_proportion,
            random_state=random_state
        )
        
        return train, val, test
    
    def create_version(
        self,
        data: pd.DataFrame,
        name: str,
        description: str = ""
    ) -> str:
        """
        Create a versioned dataset.
        
        Args:
            data: DataFrame to version
            name: Dataset name
            description: Optional description
            
        Returns:
            Version hash
        """
        # Generate version hash
        data_str = data.to_json()
        version_hash = hashlib.md5(data_str.encode()).hexdigest()[:8]
        
        # Save dataset
        filename = f"{name}_v{version_hash}.csv"
        filepath = self.data_dir / "labeled" / filename
        self.save_dataset(data, str(filepath))
        
        # Save metadata
        metadata = {
            "name": name,
            "version": version_hash,
            "description": description,
            "rows": len(data),
            "columns": list(data.columns),
            "created_at": pd.Timestamp.now().isoformat(),
        }
        
        metadata_path = self.data_dir / "labeled" / f"{name}_v{version_hash}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Created dataset version: {version_hash}")
        return version_hash
    
    def merge_datasets(
        self,
        datasets: List[pd.DataFrame],
        how: str = "concat"
    ) -> pd.DataFrame:
        """
        Merge multiple datasets.
        
        Args:
            datasets: List of DataFrames to merge
            how: Merge method ('concat' or 'join')
            
        Returns:
            Merged DataFrame
        """
        if how == "concat":
            return pd.concat(datasets, ignore_index=True)
        elif how == "join":
            result = datasets[0]
            for df in datasets[1:]:
                result = result.merge(df, how='outer')
            return result
        else:
            raise ValueError(f"Unsupported merge method: {how}")
    
    def sample_dataset(
        self,
        data: pd.DataFrame,
        n: Optional[int] = None,
        frac: Optional[float] = None,
        stratify_by: Optional[str] = None,
        random_state: int = 42
    ) -> pd.DataFrame:
        """
        Sample from dataset.
        
        Args:
            data: DataFrame to sample from
            n: Number of samples (mutually exclusive with frac)
            frac: Fraction of samples (mutually exclusive with n)
            stratify_by: Column to stratify by
            random_state: Random seed
            
        Returns:
            Sampled DataFrame
        """
        if stratify_by and stratify_by in data.columns:
            # Stratified sampling
            return data.groupby(stratify_by, group_keys=False).apply(
                lambda x: x.sample(n=n, frac=frac, random_state=random_state)
            )
        else:
            # Simple random sampling
            return data.sample(n=n, frac=frac, random_state=random_state)
    
    def get_dataset_info(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Get dataset information.
        
        Args:
            data: DataFrame to analyze
            
        Returns:
            Dictionary with dataset info
        """
        return {
            "rows": len(data),
            "columns": len(data.columns),
            "column_names": list(data.columns),
            "dtypes": data.dtypes.to_dict(),
            "memory_usage_mb": data.memory_usage(deep=True).sum() / 1024 / 1024,
            "null_counts": data.isnull().sum().to_dict(),
        }
