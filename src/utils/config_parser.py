"""
Configuration parsing utilities
"""

import yaml
import json
from pathlib import Path
from typing import Dict, Any, Union

class ConfigParser:
    """Configuration file parser and manager"""

    def __init__(self, config_path: Union[str, Path] = None):
        """
        Args:
            config_path: Path to configuration file
        """
        self.config_path = Path(config_path) if config_path else None
        self.config = {}

        if self.config_path and self.config_path.exists():
            self.load_config()

    def load_config(self, config_path: Union[str, Path] = None) -> Dict[str, Any]:
        """
        Load configuration from file

        Args:
            config_path: Path to configuration file

        Returns:
            Dict containing configuration
        """
        if config_path:
            self.config_path = Path(config_path)

        if not self.config_path.exists():
            raise FileNotFoundError(f"Config file not found: {self.config_path}")

        # Determine file format
        suffix = self.config_path.suffix.lower()

        with open(self.config_path, 'r', encoding='utf-8') as f:
            if suffix in ['.yaml', '.yml']:
                self.config = yaml.safe_load(f)
            elif suffix == '.json':
                self.config = json.load(f)
            else:
                raise ValueError(f"Unsupported config format: {suffix}")

        return self.config

    def save_config(self, config_path: Union[str, Path] = None, 
                   config_data: Dict[str, Any] = None) -> None:
        """
        Save configuration to file

        Args:
            config_path: Path to save configuration
            config_data: Configuration data to save
        """
        if config_path:
            self.config_path = Path(config_path)

        data = config_data or self.config

        # Create directory if it doesn't exist
        self.config_path.parent.mkdir(parents=True, exist_ok=True)

        # Determine file format
        suffix = self.config_path.suffix.lower()

        with open(self.config_path, 'w', encoding='utf-8') as f:
            if suffix in ['.yaml', '.yml']:
                yaml.dump(data, f, default_flow_style=False, indent=2)
            elif suffix == '.json':
                json.dump(data, f, indent=2)
            else:
                raise ValueError(f"Unsupported config format: {suffix}")

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key

        Args:
            key: Configuration key (supports dot notation)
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
        Set configuration value by key

        Args:
            key: Configuration key (supports dot notation)
            value: Value to set
        """
        keys = key.split('.')
        config = self.config

        # Navigate to the parent dictionary
        for k in keys[:-1]:
            if k not in config or not isinstance(config[k], dict):
                config[k] = {}
            config = config[k]

        # Set the value
        config[keys[-1]] = value

    def update_config(self, updates: Dict[str, Any]) -> None:
        """
        Update configuration with new values

        Args:
            updates: Dictionary of updates
        """
        self._deep_update(self.config, updates)

    def _deep_update(self, base_dict: Dict[str, Any], 
                    update_dict: Dict[str, Any]) -> None:
        """Recursively update nested dictionaries"""
        for key, value in update_dict.items():
            if (key in base_dict and isinstance(base_dict[key], dict) 
                and isinstance(value, dict)):
                self._deep_update(base_dict[key], value)
            else:
                base_dict[key] = value

    def validate_config(self, required_keys: list) -> bool:
        """
        Validate that required keys exist in configuration

        Args:
            required_keys: List of required configuration keys

        Returns:
            bool: True if all required keys exist
        """
        for key in required_keys:
            if self.get(key) is None:
                raise ValueError(f"Required configuration key missing: {key}")
        return True

    def merge_configs(self, *config_paths: Union[str, Path]) -> Dict[str, Any]:
        """
        Merge multiple configuration files

        Args:
            config_paths: Paths to configuration files

        Returns:
            Merged configuration dictionary
        """
        merged_config = {}

        for config_path in config_paths:
            parser = ConfigParser(config_path)
            self._deep_update(merged_config, parser.config)

        self.config = merged_config
        return merged_config

def load_yaml_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Simple function to load YAML configuration

    Args:
        config_path: Path to YAML file

    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def save_yaml_config(config: Dict[str, Any], 
                    config_path: Union[str, Path]) -> None:
    """
    Simple function to save YAML configuration

    Args:
        config: Configuration dictionary
        config_path: Path to save YAML file
    """
    Path(config_path).parent.mkdir(parents=True, exist_ok=True)

    with open(config_path, 'w', encoding='utf-8') as f:
        yaml.dump(config, f, default_flow_style=False, indent=2)
