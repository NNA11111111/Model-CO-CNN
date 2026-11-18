import cv2
import numpy as np
from typing import Tuple

_CLAHE_CACHE = {}


def get_clahe(clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (4, 4)) -> cv2.CLAHE:
    key = (float(clip_limit), int(tile_grid_size[0]), int(tile_grid_size[1]))
    if key not in _CLAHE_CACHE:
        _CLAHE_CACHE[key] = cv2.createCLAHE(clipLimit=key[0], tileGridSize=(key[1], key[2]))
    return _CLAHE_CACHE[key]


def apply_clahe(
    img_uint8: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (4, 4),
) -> np.ndarray:
    """Áp dụng CLAHE lên ảnh xám uint8 (H, W)."""
    if img_uint8.dtype != np.uint8:
        img_uint8 = np.clip(img_uint8, 0, 255).astype(np.uint8)
    clahe = get_clahe(clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    return clahe.apply(img_uint8)


def preprocess_fer_image(
    img_uint8: np.ndarray,
    apply_clahe_flag: bool = True,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (4, 4),
) -> np.ndarray:
    """
    Tiền xử lý ảnh xám uint8 (48, 48) -> float32 (48, 48) trong đoạn [-1.0, 1.0].
    """
    if img_uint8.ndim == 3:
        img_uint8 = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2GRAY)
    if apply_clahe_flag:
        img_proc = apply_clahe(img_uint8, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    else:
        img_proc = img_uint8
    img_float = img_proc.astype(np.float32) / 255.0
    img_norm = (img_float - 0.5) / 0.5
    return img_norm


def denormalize_fer_image(img_norm: np.ndarray) -> np.ndarray:
    """Đưa ảnh từ [-1.0, 1.0] về lại uint8 [0, 255] để hiển thị Grad-CAM."""
    img = (img_norm * 0.5 + 0.5) * 255.0
    return np.clip(img, 0, 255).astype(np.uint8)
