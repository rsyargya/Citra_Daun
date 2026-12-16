"""
image_io.py — Modul pembacaan, validasi, dan normalisasi citra.

Tanggung jawab:
- Membaca file gambar dari upload Streamlit (UploadedFile) atau path
- Validasi format (JPG, JPEG, PNG) dan keterbacaan
- Validasi 3 kanal warna (BGR)
- Koreksi orientasi berdasarkan metadata EXIF
- Menyimpan metadata dimensi awal

Catatan:
- Modul ini TIDAK melakukan segmentasi atau enhancement warna.
- Format yang didukung: JPG, JPEG, PNG sesuai PRD §7.2.
"""

import cv2
import numpy as np
from PIL import Image, ExifTags
import io
from typing import Tuple, Optional, Dict, Any


# Format file yang didukung (lowercase, dengan titik)
SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png"}


def validate_file_format(file_name: str) -> Tuple[bool, str]:
    """
    Validasi apakah nama file memiliki ekstensi yang didukung.

    Args:
        file_name: Nama file yang akan divalidasi.

    Returns:
        Tuple (is_valid, message).
    """
    if not file_name:
        return False, "Nama file kosong."

    # Ambil ekstensi file
    dot_index = file_name.rfind(".")
    if dot_index == -1:
        return False, f"File '{file_name}' tidak memiliki ekstensi."

    ext = file_name[dot_index:].lower()
    if ext not in SUPPORTED_FORMATS:
        return False, (
            f"Format '{ext}' tidak didukung. "
            f"Format yang didukung: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    return True, "Format valid."


def read_image_from_bytes(file_bytes: bytes) -> Optional[np.ndarray]:
    """
    Baca citra dari bytes menjadi array BGR OpenCV.

    Args:
        file_bytes: Isi file dalam bentuk bytes.

    Returns:
        Array BGR numpy, atau None jika gagal dibaca.
    """
    if not file_bytes:
        return None

    # Decode bytes ke array numpy
    np_arr = np.frombuffer(file_bytes, dtype=np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    return image  # None jika decode gagal


def read_image_from_path(file_path: str) -> Optional[np.ndarray]:
    """
    Baca citra dari path file menjadi array BGR OpenCV.

    Args:
        file_path: Path absolut atau relatif ke file gambar.

    Returns:
        Array BGR numpy, atau None jika gagal dibaca.
    """
    if not file_path:
        return None

    image = cv2.imread(file_path, cv2.IMREAD_COLOR)

    return image  # None jika file tidak ditemukan atau rusak


def validate_image(image: Optional[np.ndarray]) -> Tuple[bool, str]:
    """
    Validasi bahwa citra berhasil dibaca dan memiliki 3 kanal warna (BGR).

    Args:
        image: Array numpy hasil pembacaan citra.

    Returns:
        Tuple (is_valid, message).
    """
    if image is None:
        return False, "File tidak dapat dibaca sebagai citra. File mungkin rusak atau formatnya tidak didukung."

    if image.ndim != 3:
        return False, f"Citra harus memiliki 3 dimensi (H, W, C), tetapi ditemukan {image.ndim} dimensi."

    if image.shape[2] != 3:
        return False, f"Citra harus memiliki 3 kanal warna (BGR), tetapi ditemukan {image.shape[2]} kanal."

    if image.shape[0] == 0 or image.shape[1] == 0:
        return False, "Citra memiliki dimensi 0 (tinggi atau lebar)."

    return True, "Citra valid."


def correct_exif_orientation(file_bytes: bytes, image: np.ndarray) -> np.ndarray:
    """
    Koreksi orientasi citra berdasarkan metadata EXIF.

    Beberapa kamera menyimpan foto dalam orientasi tertentu dan mengandalkan
    metadata EXIF untuk menampilkan orientasi yang benar. Fungsi ini menerapkan
    rotasi/flip sesuai tag orientasi EXIF.

    Args:
        file_bytes: Bytes file asli (untuk membaca EXIF via Pillow).
        image: Array BGR yang sudah dibaca OpenCV.

    Returns:
        Array BGR dengan orientasi yang sudah dikoreksi.
    """
    try:
        pil_image = Image.open(io.BytesIO(file_bytes))
        exif_data = pil_image._getexif()

        if exif_data is None:
            return image

        # Cari tag Orientation
        orientation_key = None
        for tag_id, tag_name in ExifTags.TAGS.items():
            if tag_name == "Orientation":
                orientation_key = tag_id
                break

        if orientation_key is None or orientation_key not in exif_data:
            return image

        orientation = exif_data[orientation_key]

        # Terapkan transformasi sesuai nilai orientasi EXIF
        # Referensi: https://exiftool.org/TagNames/EXIF.html
        if orientation == 2:
            image = cv2.flip(image, 1)  # Mirror horizontal
        elif orientation == 3:
            image = cv2.rotate(image, cv2.ROTATE_180)
        elif orientation == 4:
            image = cv2.flip(image, 0)  # Mirror vertical
        elif orientation == 5:
            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
            image = cv2.flip(image, 1)
        elif orientation == 6:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif orientation == 7:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            image = cv2.flip(image, 1)
        elif orientation == 8:
            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        # orientation == 1: normal, tidak perlu rotasi

    except Exception:
        # Jika EXIF gagal dibaca, kembalikan gambar tanpa perubahan.
        # Ini bukan error fatal — banyak file PNG tidak memiliki EXIF.
        pass

    return image


def get_image_metadata(image: np.ndarray, file_name: str = "") -> Dict[str, Any]:
    """
    Kumpulkan metadata dasar dari citra.

    Args:
        image: Array BGR numpy.
        file_name: Nama file sumber.

    Returns:
        Dictionary berisi metadata citra.
    """
    height, width = image.shape[:2]
    channels = image.shape[2] if image.ndim == 3 else 1

    return {
        "file_name": file_name,
        "original_height": height,
        "original_width": width,
        "channels": channels,
        "total_pixels": height * width,
    }


def load_image(file_bytes: bytes, file_name: str) -> Tuple[Optional[np.ndarray], Dict[str, Any], str]:
    """
    Fungsi utama untuk memuat citra dari upload: validasi format, baca,
    validasi isi, koreksi EXIF, dan kumpulkan metadata.

    Args:
        file_bytes: Bytes dari file yang diupload.
        file_name: Nama file asli.

    Returns:
        Tuple (image, metadata, error_message).
        Jika berhasil: (np.ndarray, dict, "").
        Jika gagal: (None, {}, pesan error).
    """
    # 1. Validasi format file
    is_valid, msg = validate_file_format(file_name)
    if not is_valid:
        return None, {}, msg

    # 2. Baca file
    image = read_image_from_bytes(file_bytes)

    # 3. Validasi citra
    is_valid, msg = validate_image(image)
    if not is_valid:
        return None, {}, msg

    # 4. Koreksi orientasi EXIF
    image = correct_exif_orientation(file_bytes, image)

    # 5. Kumpulkan metadata (setelah koreksi orientasi, sebelum resize)
    metadata = get_image_metadata(image, file_name)

    return image, metadata, ""

