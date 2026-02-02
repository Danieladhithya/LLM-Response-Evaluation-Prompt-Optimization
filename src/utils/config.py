"""Configuration management."""

import os
from typing import Dict, Any, Optional
from pathlib import Path
import yaml
from dotenv import load_dotenv


class Config:
    """Configuration manager for the evaluation framework."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            config_path: Optional path to config file
        """
        # Load environment variables
        load_dotenv()
        
        # Default configuration
        self.config: Dict[str, Any] = {
            "evaluation": {
                "default_weights": {
                    "accuracy": 0.4,
                    "relevance": 0.3,
                    "hallucination": 0.3,
                },
                "parallel_processing": True,
                "max_workers": 4,
                "cache_results": True,
            },
            "prompt_optimization": {
                "max_iterations": 10,
                "improvement_threshold": 0.05,
                "ab_test_significance": 0.05,
            },
            "reporting": {
                "output_dir": "results",
                "generate_visualizations": True,
                "export_format": "html",
            },
            "models": {
                "sentence_transformer": "all-MiniLM-L6-v2",
                "use_gpu": False,
            },
            "data": {
                "data_dir": "data",
                "cache_dir": ".cache",
                "benchmark_dir": "data/benchmark",
            },
        }
        
        # Load from file if provided
        if config_path and Path(config_path).exists():
            self.load_from_file(config_path)
    
    def load_from_file(self, filepath: str) -> None:
        """Load configuration from YAML file."""
        with open(filepath, 'r') as f:
            file_config = yaml.safe_load(f)
        
        # Merge with defaults
        self._deep_update(self.config, file_config)
    
    def save_to_file(self, filepath: str) -> None:
        """Save configuration to YAML file."""
        with open(filepath, 'w') as f:
            yaml.dump(self.config, f, default_flow_style=False)
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value.
        
        Args:
            key: Configuration key (supports dot notation, e.g., 'evaluation.default_weights')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value.
        
        Args:
            key: Configuration key (supports dot notation)
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def _deep_update(self, base: Dict, update: Dict) -> None:
        """Deep update dictionary."""
        for key, value in update.items():
            if isinstance(value, dict) and key in base and isinstance(base[key], dict):
                self._deep_update(base[key], value)
            else:
                base[key] = value
    
    def get_env(self, key: str, default: Optional[str] = None) -> Optional[str]:
        """Get environment variable."""
        return os.getenv(key, default)


# Global config instance
_config = None


def get_config(config_path: Optional[str] = None) -> Config:
    """Get global configuration instance."""
    global _config
    if _config is None:
        _config = Config(config_path)
    return _config
