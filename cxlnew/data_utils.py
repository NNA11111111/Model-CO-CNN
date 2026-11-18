import os
import json
import hashlib
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

# Danh sách 8 lớp gốc của FER+
EMOTION_COLS_8: List[str] = [
    "neutral",
    "happiness",
    "surprise",
    "sadness",
    "anger",
    "disgust",
    "fear",
    "contempt",
]

EMOTION_NAMES_8: List[str] = [
    "Neutral",
    "Happiness",
    "Surprise",
    "Sadness",
    "Anger",
    "Disgust",
    "Fear",
    "Contempt",
]

# Danh sách 7 lớp sau khi gộp Disgust (5) + Contempt (7) theo Phương án 1A
EMOTION_COLS_7: List[str] = [
    "neutral",
    "happiness",
    "surprise",
    "sadness",
    "anger",
    "disgust_contempt",
    "fear",
]

EMOTION_NAMES_7: List[str] = [
    "Neutral",
    "Happiness",
    "Surprise",
    "Sadness",
    "Anger",
    "Disgust+Contempt",
    "Fear",
]

EMOTION_COLS = EMOTION_COLS_8


def get_emotion_names(merge_disgust_contempt: bool = True) -> List[str]:
    """Trả về danh sách tên cảm xúc (7 lớp nếu gộp Disgust+Contempt, ngược lại 8 lớp)."""
    return EMOTION_NAMES_7 if merge_disgust_contempt else EMOTION_NAMES_8


def compute_sha256_pixels(img_uint8: np.ndarray) -> str:
    """Tính mã băm SHA-256 trên mảng điểm ảnh uint8."""
    return hashlib.sha256(np.ascontiguousarray(img_uint8).tobytes()).hexdigest()


def compute_dhash_64(img_uint8: np.ndarray) -> int:
    """Tính mã băm 64-bit dHash bằng cách thu nhỏ về 9x8 và so sánh pixel kề ngang."""
    resized = cv2.resize(img_uint8, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    hash_val = 0
    for bit in bits:
        hash_val = (hash_val << 1) | int(bit)
    return int(hash_val)


def hamming_distance_64(h1: int, h2: int) -> int:
    """Khoảng cách Hamming giữa hai số nguyên 64-bit."""
    return bin(h1 ^ h2).count("1")


def parse_fer_pixels(pixel_str: str, image_size: int = 48) -> np.ndarray:
    """Chuyển chuỗi 2304 số nguyên cách nhau bởi dấu cách thành ảnh uint8 (48, 48)."""
    arr = np.fromstring(str(pixel_str).strip(), dtype=np.uint8, sep=" ")
    return arr.reshape((image_size, image_size))


def _evaluate_row_validity(
    votes_8: np.ndarray,
    unknown_vote: float,
    nf_vote: float,
    drop_ties: bool = True,
) -> Tuple[bool, str, np.ndarray, int, float]:
    """
    Áp dụng quy tắc lọc phiếu bầu đám đông FER+ (Barsoum et al., ICMI 2016):
    1. Các phiếu bầu <= 1 bị coi là nhiễu và gán về 0.
    2. Loại bỏ ảnh nếu tổng phiếu hợp lệ == 0.
    3. Loại bỏ ảnh nếu max_vote <= unknown hoặc max_vote <= NF.
    4. Loại bỏ ảnh nếu có >= 2 cảm xúc đồng hạng cao nhất (khi drop_ties=True).
    """
    cleaned = np.where(votes_8 > 1, votes_8, 0.0).astype(np.float32)
    valid_sum = float(cleaned.sum())
    if valid_sum <= 0.0:
        return False, "zero_valid_votes", np.zeros(8, dtype=np.float32), -1, 0.0

    max_vote = float(cleaned.max())
    if max_vote <= float(unknown_vote) or max_vote <= float(nf_vote):
        return False, "unknown_or_nf_dominant", np.zeros(8, dtype=np.float32), -1, max_vote

    max_indices = np.where(cleaned == max_vote)[0]
    if len(max_indices) > 1 and drop_ties:
        return False, "tie_max_vote", np.zeros(8, dtype=np.float32), -1, max_vote

    y_soft = cleaned / valid_sum
    y_hard = int(max_indices[0])
    return True, "valid", y_soft, y_hard, max_vote


def compute_crowd_sample_weight(
    y_soft: np.ndarray,
    valid_vote_sum: Optional[np.ndarray] = None,
    total_vote_sum: Optional[np.ndarray] = None,
    entropy_penalty: float = 0.45,
    min_weight: float = 0.25,
    max_weight: float = 1.00,
) -> np.ndarray:
    """
    Tính trọng số độ tin cậy đám đông w_i^crowd in [0.25, 1.00] cho từng bức ảnh:
    w_i = clip((1 - entropy_penalty * H(y_i)/ln(C)) * (valid_votes / total_votes), min_w, max_w)
    """
    eps = 1e-8
    num_classes = y_soft.shape[1]
    p = np.clip(y_soft, eps, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    entropy = -np.sum(p * np.log(p), axis=1)
    norm_entropy = entropy / np.log(float(num_classes))

    clarity = 1.0 - entropy_penalty * norm_entropy
    if valid_vote_sum is not None and total_vote_sum is not None:
        ratio = np.clip(valid_vote_sum / np.maximum(total_vote_sum, 1.0), 0.5, 1.0)
    else:
        ratio = np.ones_like(clarity)

    weights = np.clip(clarity * ratio, min_weight, max_weight).astype(np.float32)
    return weights


def merge_8_to_7_postsplit(
    y_soft_8: np.ndarray,
    y_hard_8: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Phương án 1A (Post-split Merge):
    Thực hiện gộp trực tiếp lớp Disgust (index 5) và Contempt (index 7) trên các tập
    Train / Val / Test đã chia sẵn để giữ nguyên 100% danh sách ảnh (split_manifest):
    - Xác suất mềm 7 lớp:
      + Các lớp 0..4 (Neutral, Happiness, Surprise, Sadness, Anger): giữ nguyên.
      + Lớp 5 mới (Disgust+Contempt): p_new[5] = p_old[5] + p_old[7].
      + Lớp 6 mới (Fear): p_new[6] = p_old[6].
    - Nhãn cứng y_hard_7:
      + Nếu y_hard_8 == 7 (Contempt) -> chuyển thành 5 (Disgust+Contempt).
      + Các nhãn 0..6 giữ nguyên (trong đó 5 là Disgust+Contempt, 6 là Fear).
    """
    n = y_soft_8.shape[0]
    y_soft_7 = np.zeros((n, 7), dtype=np.float32)
    y_soft_7[:, 0:5] = y_soft_8[:, 0:5]
    y_soft_7[:, 5] = y_soft_8[:, 5] + y_soft_8[:, 7]  # Disgust + Contempt
    y_soft_7[:, 6] = y_soft_8[:, 6]                   # Fear

    row_sums = np.maximum(y_soft_7.sum(axis=1, keepdims=True), 1e-8)
    y_soft_7 = y_soft_7 / row_sums

    y_hard_7 = np.where(y_hard_8 == 7, 5, y_hard_8).astype(np.int64)
    return y_soft_7, y_hard_7


def parse_soft_label_string(soft_str: Any, expected_dim: int = 8) -> np.ndarray:
    """
    Chuyển chuỗi xác suất nhãn mềm cách nhau bởi dấu cách hoặc dấu phẩy
    (ví dụ: "0.000000 0.000000 0.777778 0.000000 0.000000 0.000000 0.222222 0.000000")
    thành vector float32 chuẩn hóa tổng bằng 1.0.
    """
    if isinstance(soft_str, (list, tuple, np.ndarray)):
        arr = np.asarray(soft_str, dtype=np.float32).flatten()
    else:
        cleaned = str(soft_str).replace(",", " ").replace("[", " ").replace("]", " ").strip()
        arr = np.fromstring(cleaned, dtype=np.float32, sep=" ")
    if arr.size not in (7, 8):
        raise ValueError(f"Cột soft_label có số chiều không hợp lệ ({arr.size}): {soft_str!r}")
    arr = np.clip(arr, 0.0, 1.0)
    s = float(arr.sum())
    if s > 0.0:
        arr = arr / s
    return arr


def _parse_presplit_dataframe(
    df_split: pd.DataFrame,
    raw_images_by_row: Optional[np.ndarray] = None,
    raw_votes_by_row: Optional[np.ndarray] = None,
    raw_unk_by_row: Optional[np.ndarray] = None,
    raw_nf_by_row: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Đọc linh hoạt 1 file CSV đã chia sẵn (`train.csv`, `val.csv` hoặc `test.csv`) từ bộ `du_lieu_dung_chung`.
    Hỗ trợ đầy đủ định dạng cột `['image_id', 'pixels', 'label_id', 'label_name', 'soft_label']`:
    - `image_id`: Lưu nguyên vẹn chuỗi mã định danh (ví dụ `f7c7eb320a9192956...`) vào `image_ids`, đồng thời giữ
      `indices` là mảng số nguyên `int64` (`0..N-1` hoặc `source_row_index`) để nạp vào PyTorch DataLoader không bị lỗi.
    - `pixels`: Đọc chuỗi 2304 pixel thành ảnh `uint8 (48, 48)`.
    - `soft_label`: Tự động tách chuỗi 8 số thực cách nhau bởi dấu cách (`"0.000000 0.000000 0.777778 ..."`)
      hoặc đọc từ 8 cột rời (`p_neutral`..`p_contempt` / `neutral`..`contempt`).
    - `label_id` / `label_name`: Đọc nhãn cứng `y_hard_8`.
    """
    cols_lower = {c.strip().lower(): c for c in df_split.columns}
    n = len(df_split)

    # 1. Xác định chỉ số dòng số nguyên (indices) và mã định danh ảnh dạng chuỗi (image_ids)
    indices = np.arange(n, dtype=np.int64)
    for num_cand in ["source_row_index", "orig_idx", "row_index", "index", "id"]:
        if num_cand in cols_lower:
            col_vals = df_split[cols_lower[num_cand]].values
            try:
                indices = col_vals.astype(np.int64)
                break
            except (ValueError, TypeError):
                pass

    if "image_id" in cols_lower:
        image_ids = df_split[cols_lower["image_id"]].astype(str).values
    else:
        image_ids = np.array([str(idx) for idx in indices], dtype=object)

    # 2. Trích xuất mảng ảnh (n, 48, 48)
    if "pixels" in cols_lower:
        pix_col = cols_lower["pixels"]
        images = np.zeros((n, 48, 48), dtype=np.uint8)
        for i, p_str in enumerate(df_split[pix_col].values):
            images[i] = parse_fer_pixels(p_str, 48)
    elif raw_images_by_row is not None:
        images = raw_images_by_row[indices]
    else:
        raise ValueError(
            "File CSV đã chia sẵn không có cột 'pixels' và không tìm thấy fer2013.csv gốc để tra cứu ảnh!"
        )

    # 3. Trích xuất phân phối nhãn mềm 8 lớp (y_soft_8) và tổng phiếu hợp lệ
    soft_str_col = cols_lower.get("soft_label") or cols_lower.get("soft_labels") or cols_lower.get("y_soft")
    p_cols_named = [cols_lower.get(f"p_{c}") or cols_lower.get(f"prob_{c}") or cols_lower.get(f"soft_{c}") for c in EMOTION_COLS_8]
    p_cols_idx = [cols_lower.get(f"p_{i}") or cols_lower.get(f"prob_{i}") or cols_lower.get(f"soft_{i}") for i in range(8)]
    v_cols_named = [cols_lower.get(c) for c in EMOTION_COLS_8]

    valid_vote_sums = np.full(n, 10.0, dtype=np.float32)
    total_vote_sums = np.full(n, 10.0, dtype=np.float32)

    if soft_str_col is not None:
        parsed_rows = [parse_soft_label_string(val) for val in df_split[soft_str_col].values]
        y_soft_8 = np.stack(parsed_rows, axis=0).astype(np.float32)
    elif all(c is not None for c in p_cols_named):
        y_soft_8 = df_split[p_cols_named].values.astype(np.float32)
    elif all(c is not None for c in p_cols_idx):
        y_soft_8 = df_split[p_cols_idx].values.astype(np.float32)
    elif all(c is not None for c in v_cols_named):
        raw_vals = df_split[v_cols_named].values.astype(np.float32)
        # Kiểm tra xem đây là xác suất (tổng ~ 1.0) hay số phiếu bầu (tổng > 1.5)
        if np.median(raw_vals.sum(axis=1)) <= 1.05:
            y_soft_8 = np.clip(raw_vals, 0.0, 1.0)
            row_s = np.maximum(y_soft_8.sum(axis=1, keepdims=True), 1e-8)
            y_soft_8 = y_soft_8 / row_s
        else:
            cleaned = np.where(raw_vals > 1.0, raw_vals, 0.0).astype(np.float32)
            row_s = cleaned.sum(axis=1, keepdims=True)
            # Dự phòng nếu mẫu đã lọc sẵn có tổng phiếu <= 1
            fallback = np.where(raw_vals > 0.0, raw_vals, 0.0).astype(np.float32)
            cleaned = np.where(row_s > 0.0, cleaned, fallback)
            row_s = np.maximum(cleaned.sum(axis=1, keepdims=True), 1e-8)
            y_soft_8 = cleaned / row_s
            valid_vote_sums = cleaned.sum(axis=1)
            unk_v = df_split[cols_lower["unknown"]].values.astype(np.float32) if "unknown" in cols_lower else np.zeros(n, dtype=np.float32)
            nf_v = df_split[cols_lower["nf"]].values.astype(np.float32) if "nf" in cols_lower else np.zeros(n, dtype=np.float32)
            total_vote_sums = raw_vals.sum(axis=1) + unk_v + nf_v
    elif raw_votes_by_row is not None:
        v8 = raw_votes_by_row[indices]
        cleaned = np.where(v8 > 1.0, v8, 0.0).astype(np.float32)
        row_s = np.maximum(cleaned.sum(axis=1, keepdims=True), 1e-8)
        y_soft_8 = cleaned / row_s
        valid_vote_sums = cleaned.sum(axis=1)
        unk_v = raw_unk_by_row[indices] if raw_unk_by_row is not None else np.zeros(n, dtype=np.float32)
        nf_v = raw_nf_by_row[indices] if raw_nf_by_row is not None else np.zeros(n, dtype=np.float32)
        total_vote_sums = v8.sum(axis=1) + unk_v + nf_v
    else:
        y_soft_8 = None

    # 4. Trích xuất nhãn cứng 8 lớp (y_hard_8)
    hard_col = None
    for cand in ["y_hard", "hard_label", "label_id", "label", "target", "emotion"]:
        if cand in cols_lower:
            hard_col = cols_lower[cand]
            break

    if hard_col is not None:
        raw_hard = df_split[hard_col].values
        if raw_hard.dtype.kind in {"U", "S", "O"}:
            name_to_id = {name.lower(): idx for idx, name in enumerate(EMOTION_COLS_8)}
            y_hard_8 = np.array([name_to_id.get(str(val).strip().lower(), 0) for val in raw_hard], dtype=np.int64)
        else:
            y_hard_8 = raw_hard.astype(np.int64)
    elif y_soft_8 is not None:
        y_hard_8 = np.argmax(y_soft_8, axis=1).astype(np.int64)
    else:
        raise ValueError("Không tìm thấy cột nhãn (y_hard/emotion/neutral..contempt) trong file CSV!")

    if y_soft_8 is None:
        # Nếu file chỉ có nhãn cứng, tạo nhãn mềm one-hot
        y_soft_8 = np.eye(8, dtype=np.float32)[np.clip(y_hard_8, 0, 7)]

    return images, y_soft_8, y_hard_8, indices, image_ids, valid_vote_sums, total_vote_sums


def load_presplit_ferplus_data(
    presplit_dir: str,
    merge_disgust_contempt: bool = True,
    fer2013_csv_path: Optional[str] = None,
    ferplus_csv_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Đọc trực tiếp 3 file `train.csv`, `val.csv`, `test.csv` từ thư mục `du_lieu_dung_chung`
    mà bạn đã chia sẵn trên Kaggle, sau đó áp dụng Phương án 1A (gộp trực tiếp Disgust [5] + Contempt [7]
    trên 3 tập đã chia).
    """
    train_csv = os.path.join(presplit_dir, "train.csv")
    val_csv = os.path.join(presplit_dir, "val.csv")
    test_csv = os.path.join(presplit_dir, "test.csv")

    for p in [train_csv, val_csv, test_csv]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Không tìm thấy file đã chia sẵn: {p}")

    df_tr = pd.read_csv(train_csv)
    df_va = pd.read_csv(val_csv)
    df_te = pd.read_csv(test_csv)

    print(f"[ OK ] Đã nạp trực tiếp 3 tập chia sẵn từ: {presplit_dir}")
    print(f"       - train.csv: {len(df_tr):,} dòng | Các cột: {list(df_tr.columns)}")
    print(f"       - val.csv  : {len(df_va):,} dòng")
    print(f"       - test.csv : {len(df_te):,} dòng")

    # Kiểm tra xem có cần nạp fer2013.csv / fer2013new.csv gốc để tra cứu phụ trợ không
    need_raw_pixels = "pixels" not in [c.strip().lower() for c in df_tr.columns]
    raw_images, raw_votes, raw_unk, raw_nf = None, None, None, None
    if need_raw_pixels and fer2013_csv_path and os.path.exists(fer2013_csv_path):
        df_fer = pd.read_csv(fer2013_csv_path)
        raw_images = np.stack([parse_fer_pixels(s, 48) for s in df_fer["pixels"].values], axis=0)
    if ferplus_csv_path and os.path.exists(ferplus_csv_path):
        df_plus = pd.read_csv(ferplus_csv_path)
        df_plus.columns = [c.strip() for c in df_plus.columns]
        raw_votes = df_plus[EMOTION_COLS_8].values.astype(np.float32)
        raw_unk = df_plus["unknown"].values.astype(np.float32) if "unknown" in df_plus.columns else np.zeros(len(df_plus), dtype=np.float32)
        raw_nf = df_plus["NF"].values.astype(np.float32) if "NF" in df_plus.columns else np.zeros(len(df_plus), dtype=np.float32)

    X_train, y_soft_train_8, y_hard_train_8, train_idx, train_image_ids, v_sum_tr, t_sum_tr = _parse_presplit_dataframe(
        df_tr, raw_images, raw_votes, raw_unk, raw_nf
    )
    X_val, y_soft_val_8, y_hard_val_8, val_idx, val_image_ids, v_sum_va, t_sum_va = _parse_presplit_dataframe(
        df_va, raw_images, raw_votes, raw_unk, raw_nf
    )
    X_test, y_soft_test_8, y_hard_test_8, test_idx, test_image_ids, v_sum_te, t_sum_te = _parse_presplit_dataframe(
        df_te, raw_images, raw_votes, raw_unk, raw_nf
    )

    # Kiểm tra nếu dữ liệu trong train.csv/val.csv/test.csv đang ở 8 lớp hay đã ở 7 lớp
    max_label_id = int(max(y_hard_train_8.max(), y_hard_val_8.max(), y_hard_test_8.max()))
    dist_8 = {
        "train": np.bincount(y_hard_train_8, minlength=max(8, max_label_id + 1)).tolist(),
        "val": np.bincount(y_hard_val_8, minlength=max(8, max_label_id + 1)).tolist(),
        "test": np.bincount(y_hard_test_8, minlength=max(8, max_label_id + 1)).tolist(),
    }

    if merge_disgust_contempt:
        if y_soft_train_8.shape[1] == 8:
            y_soft_train, y_hard_train = merge_8_to_7_postsplit(y_soft_train_8, y_hard_train_8)
            y_soft_val, y_hard_val = merge_8_to_7_postsplit(y_soft_val_8, y_hard_val_8)
            y_soft_test, y_hard_test = merge_8_to_7_postsplit(y_soft_test_8, y_hard_test_8)
        else:
            y_soft_train, y_hard_train = y_soft_train_8, y_hard_train_8
            y_soft_val, y_hard_val = y_soft_val_8, y_hard_val_8
            y_soft_test, y_hard_test = y_soft_test_8, y_hard_test_8
        emotion_names = EMOTION_NAMES_7
        num_classes = 7
        rare_classes = (5, 6)  # 5: Disgust+Contempt, 6: Fear
    else:
        y_soft_train, y_hard_train = y_soft_train_8, y_hard_train_8
        y_soft_val, y_hard_val = y_soft_val_8, y_hard_val_8
        y_soft_test, y_hard_test = y_soft_test_8, y_hard_test_8
        emotion_names = EMOTION_NAMES_8
        num_classes = 8
        rare_classes = (5, 6, 7)

    # Nếu trong file CSV có sẵn cột sample_weight / w_train thì ưu tiên sử dụng, nếu không thì tự tính
    cols_tr_lower = {c.strip().lower(): c for c in df_tr.columns}
    cols_va_lower = {c.strip().lower(): c for c in df_va.columns}
    w_col_tr = cols_tr_lower.get("sample_weight") or cols_tr_lower.get("w_train") or cols_tr_lower.get("crowd_weight")
    w_col_va = cols_va_lower.get("sample_weight") or cols_va_lower.get("w_val") or cols_va_lower.get("crowd_weight")

    if w_col_tr is not None:
        w_train = df_tr[w_col_tr].values.astype(np.float32)
    else:
        w_train = compute_crowd_sample_weight(y_soft_train, v_sum_tr, t_sum_tr)

    if w_col_va is not None:
        w_val = df_va[w_col_va].values.astype(np.float32)
    else:
        w_val = compute_crowd_sample_weight(y_soft_val, v_sum_va, t_sum_va)

    dist_final = {
        "train": np.bincount(y_hard_train, minlength=num_classes).tolist(),
        "val": np.bincount(y_hard_val, minlength=num_classes).tolist(),
        "test": np.bincount(y_hard_test, minlength=num_classes).tolist(),
    }

    total_kept = len(X_train) + len(X_val) + len(X_test)
    return {
        "X_train": X_train,
        "y_soft_train": y_soft_train,
        "y_hard_train": y_hard_train,
        "w_train": w_train,
        "train_indices": train_idx,
        "train_image_ids": train_image_ids,
        "X_val": X_val,
        "y_soft_val": y_soft_val,
        "y_hard_val": y_hard_val,
        "w_val": w_val,
        "val_indices": val_idx,
        "val_image_ids": val_image_ids,
        "X_test": X_test,
        "y_soft_test": y_soft_test,
        "y_hard_test": y_hard_test,
        "test_indices": test_idx,
        "test_image_ids": test_image_ids,
        "emotion_names": emotion_names,
        "num_classes": num_classes,
        "rare_classes": rare_classes,
        "merge_disgust_contempt": merge_disgust_contempt,
        "stats": {
            "total_raw": total_kept,
            "tier1_exact_dropped": 0,
            "tier2_neardup_dropped": 0,
            "total_valid_kept": total_kept,
            "dist_8_original": dist_8,
            "dist_final": dist_final,
        },
    }


def load_and_clean_ferplus_data(
    fer2013_csv_path: Optional[str] = None,
    ferplus_csv_path: Optional[str] = None,
    presplit_dir: Optional[str] = None,
    split_ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    split_seed: int = 42,
    merge_disgust_contempt: bool = True,
    near_dup_hamming: int = 0,
    near_dup_mad_threshold: float = 15.0,
    manifest_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Hàm nạp dữ liệu tổng quát:
    - ƯU TIÊN 1: Nếu `presplit_dir` có chứa `train.csv`, `val.csv`, `test.csv` (như bộ `dl chia san / du_lieu_dung_chung`
      của bạn trên Kaggle), đọc thẳng 3 tập đã chia sẵn và áp dụng Phương án 1A gộp `Disgust (5) + Contempt (7)`.
    - ƯU TIÊN 2: Nếu không truyền `presplit_dir`, tự động đọc từ `fer2013.csv` + `fer2013new.csv`, khử trùng 2 tầng,
      chia Stratified 70/15/15 và gộp Phương án 1A.
    """
    if presplit_dir is not None and all(
        os.path.exists(os.path.join(presplit_dir, fname))
        for fname in ["train.csv", "val.csv", "test.csv"]
    ):
        return load_presplit_ferplus_data(
            presplit_dir=presplit_dir,
            merge_disgust_contempt=merge_disgust_contempt,
            fer2013_csv_path=fer2013_csv_path,
            ferplus_csv_path=ferplus_csv_path,
        )

    if not fer2013_csv_path or not ferplus_csv_path:
        raise FileNotFoundError(
            "Không tìm thấy bộ `train.csv / val.csv / test.csv` trong `presplit_dir`, cũng không có `fer2013.csv` + `fer2013new.csv`!"
        )

    df_fer = pd.read_csv(fer2013_csv_path)
    df_plus = pd.read_csv(ferplus_csv_path)
    df_plus.columns = [c.strip() for c in df_plus.columns]

    if len(df_fer) != len(df_plus):
        raise ValueError(f"Số dòng không khớp: fer2013={len(df_fer)} vs ferplus={len(df_plus)}")

    n_total = len(df_fer)
    votes_matrix = df_plus[EMOTION_COLS_8].values.astype(np.float32)
    unknown_col = df_plus["unknown"].values.astype(np.float32) if "unknown" in df_plus.columns else np.zeros(n_total)
    nf_col = df_plus["NF"].values.astype(np.float32) if "NF" in df_plus.columns else np.zeros(n_total)

    images = np.zeros((n_total, 48, 48), dtype=np.uint8)
    sha_hashes: List[str] = []
    is_valid_arr = np.zeros(n_total, dtype=bool)
    y_soft_all = np.zeros((n_total, 8), dtype=np.float32)
    y_hard_all = np.full(n_total, -1, dtype=np.int64)
    max_votes = np.zeros(n_total, dtype=np.float32)
    valid_vote_sums = np.zeros(n_total, dtype=np.float32)
    total_vote_sums = np.zeros(n_total, dtype=np.float32)
    drop_reasons: List[str] = []

    for i in range(n_total):
        img = parse_fer_pixels(df_fer.iloc[i]["pixels"], 48)
        images[i] = img
        sha_hashes.append(compute_sha256_pixels(img))

        v8 = votes_matrix[i]
        unk = unknown_col[i]
        nf = nf_col[i]
        ok, reason, y_s, y_h, mv = _evaluate_row_validity(v8, unk, nf, drop_ties=True)
        is_valid_arr[i] = ok
        drop_reasons.append(reason)
        y_soft_all[i] = y_s
        y_hard_all[i] = y_h
        max_votes[i] = mv
        cleaned_v = np.where(v8 > 1, v8, 0.0)
        valid_vote_sums[i] = float(cleaned_v.sum())
        total_vote_sums[i] = float(v8.sum() + unk + nf)

    df_meta = pd.DataFrame({
        "source_row_index": np.arange(n_total),
        "sha256": sha_hashes,
        "_is_valid": is_valid_arr,
        "max_vote": max_votes,
        "reason": drop_reasons,
    })
    df_meta_sorted = df_meta.sort_values(
        by=["_is_valid", "max_vote", "source_row_index"],
        ascending=[False, False, True],
    )
    df_tier1 = df_meta_sorted.drop_duplicates(subset=["sha256"], keep="first").sort_values("source_row_index")
    tier1_dropped = n_total - len(df_tier1)

    df_valid_t1 = df_tier1[df_tier1["_is_valid"]].copy()
    valid_indices_t1 = df_valid_t1["source_row_index"].values

    dhashes = [compute_dhash_64(images[idx]) for idx in valid_indices_t1]
    df_valid_t1["dhash"] = dhashes

    kept_after_tier2: List[int] = []
    tier2_dropped = 0
    for _, grp in df_valid_t1.groupby("dhash", sort=False):
        idxs = grp["source_row_index"].values.tolist()
        if len(idxs) == 1:
            kept_after_tier2.append(idxs[0])
        else:
            idxs_sorted = sorted(idxs, key=lambda idx: (-max_votes[idx], idx))
            cluster_reps: List[int] = []
            for candidate in idxs_sorted:
                is_near_dup = False
                for rep in cluster_reps:
                    mad = float(np.mean(np.abs(images[candidate].astype(np.float32) - images[rep].astype(np.float32))))
                    if mad <= near_dup_mad_threshold:
                        is_near_dup = True
                        break
                if not is_near_dup:
                    cluster_reps.append(candidate)
                else:
                    tier2_dropped += 1
            kept_after_tier2.extend(cluster_reps)

    kept_indices = np.array(sorted(kept_after_tier2), dtype=np.int64)

    if manifest_dir is not None and all(
        os.path.exists(os.path.join(manifest_dir, fname))
        for fname in ["train_ids.csv", "val_ids.csv", "test_ids.csv"]
    ):
        train_idx = pd.read_csv(os.path.join(manifest_dir, "train_ids.csv"))["source_row_index"].values.astype(np.int64)
        val_idx = pd.read_csv(os.path.join(manifest_dir, "val_ids.csv"))["source_row_index"].values.astype(np.int64)
        test_idx = pd.read_csv(os.path.join(manifest_dir, "test_ids.csv"))["source_row_index"].values.astype(np.int64)
    else:
        y_kept_8 = y_hard_all[kept_indices]
        train_ratio, val_ratio, test_ratio = split_ratios
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(val_ratio + test_ratio), random_state=split_seed)
        train_rel, temp_rel = next(sss1.split(kept_indices, y_kept_8))

        temp_indices = kept_indices[temp_rel]
        y_temp_8 = y_kept_8[temp_rel]
        relative_test_ratio = test_ratio / (val_ratio + test_ratio)
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=relative_test_ratio, random_state=split_seed)
        val_rel, test_rel = next(sss2.split(temp_indices, y_temp_8))

        train_idx = kept_indices[train_rel]
        val_idx = temp_indices[val_rel]
        test_idx = temp_indices[test_rel]

        if manifest_dir is not None:
            os.makedirs(manifest_dir, exist_ok=True)
            pd.DataFrame({"source_row_index": train_idx}).to_csv(os.path.join(manifest_dir, "train_ids.csv"), index=False)
            pd.DataFrame({"source_row_index": val_idx}).to_csv(os.path.join(manifest_dir, "val_ids.csv"), index=False)
            pd.DataFrame({"source_row_index": test_idx}).to_csv(os.path.join(manifest_dir, "test_ids.csv"), index=False)

    X_train, y_soft_train_8, y_hard_train_8 = images[train_idx], y_soft_all[train_idx], y_hard_all[train_idx]
    X_val, y_soft_val_8, y_hard_val_8 = images[val_idx], y_soft_all[val_idx], y_hard_all[val_idx]
    X_test, y_soft_test_8, y_hard_test_8 = images[test_idx], y_soft_all[test_idx], y_hard_all[test_idx]

    dist_8 = {
        "train": np.bincount(y_hard_train_8, minlength=8).tolist(),
        "val": np.bincount(y_hard_val_8, minlength=8).tolist(),
        "test": np.bincount(y_hard_test_8, minlength=8).tolist(),
    }

    if merge_disgust_contempt:
        y_soft_train, y_hard_train = merge_8_to_7_postsplit(y_soft_train_8, y_hard_train_8)
        y_soft_val, y_hard_val = merge_8_to_7_postsplit(y_soft_val_8, y_hard_val_8)
        y_soft_test, y_hard_test = merge_8_to_7_postsplit(y_soft_test_8, y_hard_test_8)
        emotion_names = EMOTION_NAMES_7
        num_classes = 7
        rare_classes = (5, 6)
    else:
        y_soft_train, y_hard_train = y_soft_train_8, y_hard_train_8
        y_soft_val, y_hard_val = y_soft_val_8, y_hard_val_8
        y_soft_test, y_hard_test = y_soft_test_8, y_hard_test_8
        emotion_names = EMOTION_NAMES_8
        num_classes = 8
        rare_classes = (5, 6, 7)

    w_train = compute_crowd_sample_weight(
        y_soft_train,
        valid_vote_sums[train_idx],
        total_vote_sums[train_idx],
    )
    w_val = compute_crowd_sample_weight(
        y_soft_val,
        valid_vote_sums[val_idx],
        total_vote_sums[val_idx],
    )

    dist_final = {
        "train": np.bincount(y_hard_train, minlength=num_classes).tolist(),
        "val": np.bincount(y_hard_val, minlength=num_classes).tolist(),
        "test": np.bincount(y_hard_test, minlength=num_classes).tolist(),
    }

    return {
        "X_train": X_train,
        "y_soft_train": y_soft_train,
        "y_hard_train": y_hard_train,
        "w_train": w_train,
        "train_indices": train_idx,
        "train_image_ids": np.array([sha_hashes[idx] for idx in train_idx], dtype=object),
        "X_val": X_val,
        "y_soft_val": y_soft_val,
        "y_hard_val": y_hard_val,
        "w_val": w_val,
        "val_indices": val_idx,
        "val_image_ids": np.array([sha_hashes[idx] for idx in val_idx], dtype=object),
        "X_test": X_test,
        "y_soft_test": y_soft_test,
        "y_hard_test": y_hard_test,
        "test_indices": test_idx,
        "test_image_ids": np.array([sha_hashes[idx] for idx in test_idx], dtype=object),
        "emotion_names": emotion_names,
        "num_classes": num_classes,
        "rare_classes": rare_classes,
        "merge_disgust_contempt": merge_disgust_contempt,
        "stats": {
            "total_raw": n_total,
            "tier1_exact_dropped": int(tier1_dropped),
            "tier2_neardup_dropped": int(tier2_dropped),
            "total_valid_kept": len(kept_indices),
            "dist_8_original": dist_8,
            "dist_final": dist_final,
        },
    }


def print_dataset_summary(data_dict: Dict[str, Any]) -> pd.DataFrame:
    """In bảng phân phối số lượng mẫu và tỷ lệ % trên 3 tập Train / Val / Test."""
    names = data_dict["emotion_names"]
    dist = data_dict["stats"]["dist_final"]
    rows = []
    n_tr = sum(dist["train"])
    n_va = sum(dist["val"])
    n_te = sum(dist["test"])
    n_all = n_tr + n_va + n_te

    for c_idx, name in enumerate(names):
        tr_c = dist["train"][c_idx]
        va_c = dist["val"][c_idx]
        te_c = dist["test"][c_idx]
        tot_c = tr_c + va_c + te_c
        rows.append({
            "Class ID": c_idx,
            "Emotion": name,
            "Train": f"{tr_c} ({100.0 * tr_c / max(n_tr, 1):.2f}%)",
            "Val": f"{va_c} ({100.0 * va_c / max(n_va, 1):.2f}%)",
            "Test": f"{te_c} ({100.0 * te_c / max(n_te, 1):.2f}%)",
            "Total": f"{tot_c} ({100.0 * tot_c / max(n_all, 1):.2f}%)",
            "Train_Count": tr_c,
            "Val_Count": va_c,
            "Test_Count": te_c,
        })
    df_summary = pd.DataFrame(rows)
    return df_summary
