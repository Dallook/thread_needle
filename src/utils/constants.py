"""Application constants and error codes for Real-time Defect Detection System."""

from enum import Enum


class ErrorCode(Enum):
    """Error codes for the application."""
    MODEL_NOT_FOUND = "E001"
    MODEL_LOAD_FAILED = "E002"
    CAMERA_CONNECT_FAILED = "E003"
    CAMERA_DISCONNECTED = "E004"
    CUDA_NOT_AVAILABLE = "E005"
    SOUND_FILE_NOT_FOUND = "E006"


# Error messages
ERROR_MESSAGES = {
    ErrorCode.MODEL_NOT_FOUND: "모델 파일(best.pt)을 찾을 수 없습니다",
    ErrorCode.MODEL_LOAD_FAILED: "모델 로드 실패",
    ErrorCode.CAMERA_CONNECT_FAILED: "카메라 연결 실패",
    ErrorCode.CAMERA_DISCONNECTED: "카메라 연결이 끊어졌습니다",
    ErrorCode.CUDA_NOT_AVAILABLE: "NVIDIA GPU/CUDA를 사용할 수 없습니다",
    ErrorCode.SOUND_FILE_NOT_FOUND: "알림 사운드 파일을 찾을 수 없습니다",
}

# Application defaults
DEFAULT_CONFIDENCE_THRESHOLD = 0.5
DEFAULT_MODEL_PATH = "best.pt"
DEFAULT_CAMERA_SOURCE = "0"
DEFAULT_ALERT_SOUND_PATH = "assets/sounds/alert.wav"
DEFAULT_CONFIG_PATH = "config.json"

# Camera settings
DEFAULT_RESOLUTION = (1280, 720)
MIN_RESOLUTION = (640, 480)

# Performance settings
TARGET_FPS = 15
MAX_DETECTION_LATENCY_MS = 500
ALERT_RESPONSE_TIME_MS = 1000

# UI settings
WINDOW_TITLE = "Real-time Defect Detection System"
WINDOW_MIN_WIDTH = 1024
WINDOW_MIN_HEIGHT = 768

# Defect types
DEFECT_TYPES = ["thread", "needle"]

# Bounding box colors (BGR format for OpenCV)
BBOX_COLOR_THREAD = (0, 0, 255)  # Red
BBOX_COLOR_NEEDLE = (0, 165, 255)  # Orange
BBOX_THICKNESS = 2
FONT_SCALE = 0.6
FONT_THICKNESS = 2
