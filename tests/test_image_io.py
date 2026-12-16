"""
test_image_io.py — Unit test untuk modul image_io.

Menguji:
- Validasi format file (ekstensi yang didukung/tidak)
- Validasi citra (3 kanal, dimensi valid, None)
- Pembacaan citra dari bytes
- Metadata citra
"""

import pytest
import numpy as np
import cv2
import sys
import os

# Tambahkan root project ke path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.image_io import (
    validate_file_format,
    validate_image,
    read_image_from_bytes,
    get_image_metadata,
    load_image,
)


class TestValidateFileFormat:
    """Test validasi format file."""

    def test_valid_jpg(self):
        is_valid, msg = validate_file_format("foto_daun.jpg")
        assert is_valid is True

    def test_valid_jpeg(self):
        is_valid, msg = validate_file_format("foto_daun.jpeg")
        assert is_valid is True

    def test_valid_png(self):
        is_valid, msg = validate_file_format("foto_daun.png")
        assert is_valid is True

    def test_valid_uppercase(self):
        is_valid, msg = validate_file_format("FOTO.JPG")
        assert is_valid is True

    def test_invalid_gif(self):
        is_valid, msg = validate_file_format("foto.gif")
        assert is_valid is False
        assert "tidak didukung" in msg

    def test_invalid_bmp(self):
        is_valid, msg = validate_file_format("foto.bmp")
        assert is_valid is False

    def test_no_extension(self):
        is_valid, msg = validate_file_format("foto_tanpa_ext")
        assert is_valid is False
        assert "ekstensi" in msg

    def test_empty_name(self):
        is_valid, msg = validate_file_format("")
        assert is_valid is False

    def test_invalid_txt(self):
        is_valid, msg = validate_file_format("dokumen.txt")
        assert is_valid is False


class TestValidateImage:
    """Test validasi isi citra."""

    def test_valid_image(self):
        # Citra BGR 100x100 3 kanal
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        is_valid, msg = validate_image(image)
        assert is_valid is True

    def test_none_image(self):
        is_valid, msg = validate_image(None)
        assert is_valid is False
        assert "tidak dapat dibaca" in msg

    def test_grayscale_image(self):
        # Citra grayscale (2 dimensi, tanpa kanal)
        image = np.zeros((100, 100), dtype=np.uint8)
        is_valid, msg = validate_image(image)
        assert is_valid is False
        assert "3 dimensi" in msg

    def test_four_channel_image(self):
        # Citra 4 kanal (BGRA)
        image = np.zeros((100, 100, 4), dtype=np.uint8)
        is_valid, msg = validate_image(image)
        assert is_valid is False
        assert "3 kanal" in msg

    def test_zero_dimension(self):
        image = np.zeros((0, 100, 3), dtype=np.uint8)
        is_valid, msg = validate_image(image)
        assert is_valid is False


class TestReadImageFromBytes:
    """Test pembacaan citra dari bytes."""

    def test_valid_jpeg_bytes(self):
        # Buat citra test sederhana dan encode ke JPEG
        test_image = np.zeros((50, 50, 3), dtype=np.uint8)
        test_image[:, :] = [0, 128, 0]  # Hijau (BGR)
        success, encoded = cv2.imencode(".jpg", test_image)
        assert success

        # Baca kembali dari bytes
        result = read_image_from_bytes(encoded.tobytes())
        assert result is not None
        assert result.shape[0] == 50
        assert result.shape[1] == 50
        assert result.shape[2] == 3

    def test_valid_png_bytes(self):
        test_image = np.zeros((30, 40, 3), dtype=np.uint8)
        success, encoded = cv2.imencode(".png", test_image)
        assert success

        result = read_image_from_bytes(encoded.tobytes())
        assert result is not None
        assert result.shape == (30, 40, 3)

    def test_invalid_bytes(self):
        result = read_image_from_bytes(b"ini bukan gambar")
        assert result is None

    def test_empty_bytes(self):
        result = read_image_from_bytes(b"")
        assert result is None


class TestGetImageMetadata:
    """Test pengumpulan metadata citra."""

    def test_metadata_content(self):
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        meta = get_image_metadata(image, "test.jpg")

        assert meta["file_name"] == "test.jpg"
        assert meta["original_width"] == 640
        assert meta["original_height"] == 480
        assert meta["channels"] == 3
        assert meta["total_pixels"] == 480 * 640

    def test_metadata_square_image(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        meta = get_image_metadata(image, "square.png")
        assert meta["original_width"] == 100
        assert meta["original_height"] == 100
        assert meta["total_pixels"] == 10000


class TestLoadImage:
    """Test fungsi load_image end-to-end."""

    def test_load_valid_image(self):
        # Buat citra test
        test_image = np.full((100, 200, 3), [0, 100, 50], dtype=np.uint8)
        success, encoded = cv2.imencode(".png", test_image)
        assert success

        image, metadata, error = load_image(encoded.tobytes(), "daun_test.png")
        assert image is not None
        assert error == ""
        assert metadata["original_width"] == 200
        assert metadata["original_height"] == 100
        assert metadata["file_name"] == "daun_test.png"

    def test_load_invalid_format(self):
        image, metadata, error = load_image(b"data", "dokumen.pdf")
        assert image is None
        assert "tidak didukung" in error

    def test_load_corrupt_file(self):
        image, metadata, error = load_image(b"corrupt data", "rusak.jpg")
        assert image is None
        assert "tidak dapat dibaca" in error

