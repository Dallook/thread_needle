"""Configuration management service."""

import json
import os
from pathlib import Path
from typing import Optional

from src.models import AppConfig
from src.utils.constants import DEFAULT_CONFIG_PATH


class ConfigService:
    """Service for loading and saving application configuration."""

    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        """Initialize the configuration service.

        Args:
            config_path: Path to the configuration JSON file.
        """
        self.config_path = Path(config_path)
        self._config: Optional[AppConfig] = None

    def load(self) -> AppConfig:
        """Load configuration from file. Returns default if file doesn't exist.

        Returns:
            AppConfig instance with loaded or default settings.
        """
        if self._config is not None:
            return self._config

        if self.config_path.exists():
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._config = AppConfig.from_dict(data)
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                print(f"Warning: Failed to load config, using defaults: {e}")
                self._config = self.get_default()
        else:
            self._config = self.get_default()

        return self._config

    def save(self, config: AppConfig) -> None:
        """Save configuration to file.

        Args:
            config: AppConfig instance to save.
        """
        self._config = config

        # Ensure parent directory exists
        self.config_path.parent.mkdir(parents=True, exist_ok=True)

        with open(self.config_path, "w", encoding="utf-8") as f:
            json.dump(config.to_dict(), f, indent=2, ensure_ascii=False)

    def get_default(self) -> AppConfig:
        """Get default configuration.

        Returns:
            AppConfig instance with default settings.
        """
        return AppConfig()

    def update(self, **kwargs) -> AppConfig:
        """Update configuration with given values.

        Args:
            **kwargs: Configuration values to update.

        Returns:
            Updated AppConfig instance.
        """
        config = self.load()

        for key, value in kwargs.items():
            if hasattr(config, key):
                setattr(config, key, value)

        self.save(config)
        return config

    def reset(self) -> AppConfig:
        """Reset configuration to defaults.

        Returns:
            Default AppConfig instance.
        """
        config = self.get_default()
        self.save(config)
        return config
