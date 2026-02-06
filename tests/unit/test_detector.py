"""Unit tests for YOLODetector."""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from src.models import DefectType, BoundingBox, DefectDetection
from src.models.detector import YOLODetector


class TestYOLODetector:
    """Tests for YOLODetector class."""

    def test_init(self):
        """Test detector initialization."""
        detector = YOLODetector()

        assert detector._model is None
        assert detector._is_loaded is False
        assert detector._model_path == ""
        assert detector._device == ""

    def test_is_loaded_initially_false(self):
        """Test that is_loaded returns False before loading."""
        detector = YOLODetector()
        assert detector.is_loaded() is False

    def test_load_model_file_not_found(self):
        """Test that load_model raises FileNotFoundError for missing file."""
        detector = YOLODetector()

        with pytest.raises(FileNotFoundError):
            detector.load_model("nonexistent_model.pt")

    def test_detect_without_model_returns_empty(self, sample_frame):
        """Test that detect returns empty list when model not loaded."""
        detector = YOLODetector()

        result = detector.detect(sample_frame, 0.5)

        assert result == []

    def test_unload(self):
        """Test unload clears model state."""
        detector = YOLODetector()
        detector._is_loaded = True
        detector._model_path = "test.pt"
        detector._model = Mock()

        detector.unload()

        assert detector._model is None
        assert detector._is_loaded is False
        assert detector._model_path == ""

    def test_get_model_path(self):
        """Test get_model_path returns correct path."""
        detector = YOLODetector()
        detector._model_path = "test_path.pt"

        assert detector.get_model_path() == "test_path.pt"

    def test_get_device(self):
        """Test get_device returns correct device."""
        detector = YOLODetector()
        detector._device = "cuda"

        assert detector.get_device() == "cuda"

    def test_get_class_names_without_model(self):
        """Test get_class_names returns empty list without model."""
        detector = YOLODetector()

        assert detector.get_class_names() == []

    @patch("src.models.detector.YOLO")
    @patch("src.models.detector.torch")
    @patch("src.models.detector.Path")
    def test_load_model_success(self, mock_path, mock_torch, mock_yolo):
        """Test successful model loading."""
        # Setup mocks
        mock_path.return_value.exists.return_value = True
        mock_torch.cuda.is_available.return_value = True
        mock_torch.cuda.get_device_name.return_value = "Test GPU"

        detector = YOLODetector()
        result = detector.load_model("test.pt")

        assert result is True
        assert detector.is_loaded() is True
        assert detector._device == "cuda"


class TestBoundingBox:
    """Tests for BoundingBox class."""

    def test_create_bbox(self):
        """Test BoundingBox creation."""
        bbox = BoundingBox(x=10, y=20, width=100, height=50)

        assert bbox.x == 10
        assert bbox.y == 20
        assert bbox.width == 100
        assert bbox.height == 50

    def test_bbox_x2_property(self):
        """Test x2 property calculation."""
        bbox = BoundingBox(x=10, y=20, width=100, height=50)
        assert bbox.x2 == 110

    def test_bbox_y2_property(self):
        """Test y2 property calculation."""
        bbox = BoundingBox(x=10, y=20, width=100, height=50)
        assert bbox.y2 == 70

    def test_bbox_to_tuple(self):
        """Test to_tuple method."""
        bbox = BoundingBox(x=10, y=20, width=100, height=50)
        assert bbox.to_tuple() == (10, 20, 100, 50)

    def test_bbox_to_xyxy(self):
        """Test to_xyxy method."""
        bbox = BoundingBox(x=10, y=20, width=100, height=50)
        assert bbox.to_xyxy() == (10, 20, 110, 70)


class TestDefectDetection:
    """Tests for DefectDetection class."""

    def test_create_detection(self, sample_bbox):
        """Test DefectDetection creation."""
        detection = DefectDetection(
            defect_type=DefectType.THREAD,
            confidence=0.85,
            bbox=sample_bbox,
        )

        assert detection.defect_type == DefectType.THREAD
        assert detection.confidence == 0.85
        assert detection.bbox == sample_bbox
        assert detection.timestamp is not None

    def test_invalid_confidence_raises_error(self, sample_bbox):
        """Test that invalid confidence raises ValueError."""
        with pytest.raises(ValueError):
            DefectDetection(
                defect_type=DefectType.THREAD,
                confidence=1.5,  # Invalid: > 1.0
                bbox=sample_bbox,
            )

    def test_invalid_negative_confidence_raises_error(self, sample_bbox):
        """Test that negative confidence raises ValueError."""
        with pytest.raises(ValueError):
            DefectDetection(
                defect_type=DefectType.THREAD,
                confidence=-0.1,  # Invalid: < 0.0
                bbox=sample_bbox,
            )
