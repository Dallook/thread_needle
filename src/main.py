"""Application entry point for Real-time Defect Detection System."""

import sys
import os

# Add project root to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6.QtWidgets import QApplication, QMessageBox, QSplashScreen
from PySide6.QtGui import QPixmap, QFont
from PySide6.QtCore import Qt

from src.models import AppConfig
from src.services.detection import DetectionPipeline
from src.ui.main_window import MainWindow
from src.utils.config import ConfigService
from src.utils.constants import (
    WINDOW_TITLE,
    ErrorCode,
    ERROR_MESSAGES,
    DEFAULT_MODEL_PATH,
)


def show_error_dialog(title: str, message: str) -> None:
    """Show an error dialog."""
    msg_box = QMessageBox()
    msg_box.setIcon(QMessageBox.Icon.Critical)
    msg_box.setWindowTitle(title)
    msg_box.setText(message)
    msg_box.exec()


def validate_model(model_path: str) -> bool:
    """Validate that the model file exists.

    Args:
        model_path: Path to the model file.

    Returns:
        True if model exists, False otherwise.
    """
    if not os.path.exists(model_path):
        return False
    return True


def main() -> int:
    """Main application entry point.

    Returns:
        Exit code (0 for success, non-zero for error).
    """
    # Create application
    app = QApplication(sys.argv)
    app.setApplicationName(WINDOW_TITLE)

    # Set default font
    font = QFont("Segoe UI", 10)
    app.setFont(font)

    # Load configuration
    config_service = ConfigService()
    config = config_service.load()

    # Validate model file exists
    if not validate_model(config.model_path):
        # Try default path
        if config.model_path != DEFAULT_MODEL_PATH and validate_model(DEFAULT_MODEL_PATH):
            config.model_path = DEFAULT_MODEL_PATH
            config_service.save(config)
        else:
            show_error_dialog(
                "Model Not Found",
                f"{ERROR_MESSAGES[ErrorCode.MODEL_NOT_FOUND]}\n\n"
                f"Expected path: {config.model_path}\n\n"
                "Please ensure best.pt is in the project root directory."
            )
            return 1

    # Create detection pipeline
    pipeline = DetectionPipeline()

    # Initialize pipeline
    try:
        pipeline.initialize(config.model_path, config.camera_source)
    except FileNotFoundError as e:
        show_error_dialog("Model Error", str(e))
        return 1
    except RuntimeError as e:
        # Camera connection failed - show warning but continue
        # User can change camera in settings
        QMessageBox.warning(
            None,
            "Camera Warning",
            f"Initial camera connection failed:\n{str(e)}\n\n"
            "You can select a different camera from settings."
        )

    # Create and show main window
    window = MainWindow(pipeline, config)
    window.show()

    # Run application
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
