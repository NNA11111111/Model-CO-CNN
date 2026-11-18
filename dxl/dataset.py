import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from typing import Dict, Optional, Sequence, Tuple, Any

from preprocessing import preprocess_fer_image


def compute_smooth_class_weights(
    y_hard: np.ndarray,
    num_classes: int = 7,
    power: float = 0.25,
    max_ratio: float = 3.0,
) -> np.ndarray:
    """
    Tính trọng số lớp lũy thừa mượt (Smooth Class Weights):
    u_c propto (1 / N_c)^power, giới hạn tỷ lệ max/min <= max_ratio và chuẩn hóa trung bình bằng 1.0.
    """
    counts = np.bincount(y_hard, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    inv_power = np.power(1.0 / counts, power)
    min_w = float(inv_power.min())
    clipped = np.minimum(inv_power, min_w * max_ratio)
    normalized = clipped / np.mean(clipped)
    return normalized.astype(np.float32)


def compute_effective_number_weights(
    y_hard: np.ndarray,
    num_classes: int = 7,
    beta: float = 0.9999,
    max_ratio: float = 3.5,
) -> np.ndarray:
    """
    Tính trọng số lớp dựa trên Số lượng mẫu hiệu dụng (Cui et al., CVPR 2019 - arXiv:1901.05555):
    E_n = (1 - beta^n) / (1 - beta), w_c = 1 / E_n.
    """
    counts = np.bincount(y_hard, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / np.maximum(effective_num, 1e-8)
    min_w = float(weights.min())
    weights = np.minimum(weights, min_w * max_ratio)
    weights = weights / np.mean(weights)
    return weights.astype(np.float32)


class FERPlusDataset(Dataset):
    """
    Dataset cho FER+ hỗ trợ cả Single-Crop (train/val/test) và chống Overfitting bằng Photometric + Geometric Augmentation.
    """

    def __init__(
        self,
        images: np.ndarray,
        y_soft: np.ndarray,
        y_hard: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
        indices: Optional[np.ndarray] = None,
        is_train: bool = False,
        img_size: int = 48,
        apply_clahe: bool = True,
        protect_rare_classes: bool = True,
        rare_classes: Sequence[int] = (5, 6),
        use_random_erasing: bool = True,
    ):
        self.images = images
        self.y_soft = y_soft.astype(np.float32)
        self.y_hard = y_hard.astype(np.int64)
        self.sample_weights = (
            sample_weights.astype(np.float32)
            if sample_weights is not None
            else np.ones(len(images), dtype=np.float32)
        )
        self.indices = (
            indices.astype(np.int64)
            if indices is not None
            else np.arange(len(images), dtype=np.int64)
        )
        self.is_train = is_train
        self.img_size = int(img_size)
        self.apply_clahe = apply_clahe
        self.protect_rare_classes = protect_rare_classes
        self.rare_classes = set(int(c) for c in rare_classes)
        self.use_random_erasing = use_random_erasing

        # Phép biến đổi hình học an toàn cho vi biểu cảm khuôn mặt
        self.spatial_aug = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=10.0,
                translate=(0.08, 0.08),
                scale=(0.92, 1.08),
                interpolation=transforms.InterpolationMode.BILINEAR,
                fill=-1.0,
            ),
        ])
        self.random_erasing = transforms.RandomErasing(
            p=0.25,
            scale=(0.02, 0.10),
            ratio=(0.3, 3.3),
            value=0.0,
        )

    def __len__(self) -> int:
        return len(self.images)

    def _resize_if_needed(self, img_norm: np.ndarray) -> np.ndarray:
        if img_norm.shape[0] != self.img_size or img_norm.shape[1] != self.img_size:
            return cv2.resize(
                img_norm,
                (self.img_size, self.img_size),
                interpolation=cv2.INTER_CUBIC,
            )
        return img_norm

    @staticmethod
    def _apply_photometric_anti_overfit(tensor_img: torch.Tensor) -> torch.Tensor:
        """
        Biến đổi độ sáng / độ tương phản nhẹ (±8%) và cộng nhiễu Gauss vi mô (std=0.015)
        để ngăn mạng học vẹt mức xám của các mẫu lặp lại trong quá trình huấn luyện.
        """
        if torch.rand(1).item() < 0.50:
            alpha = 1.0 + (torch.rand(1).item() * 0.16 - 0.08)  # Contrast [0.92, 1.08]
            beta = torch.rand(1).item() * 0.12 - 0.06           # Brightness [-0.06, +0.06]
            tensor_img = tensor_img * alpha + beta
        if torch.rand(1).item() < 0.30:
            noise = torch.randn_like(tensor_img) * 0.015
            tensor_img = tensor_img + noise
        return torch.clamp(tensor_img, -1.0, 1.0)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        raw_img = self.images[idx]
        y_s = self.y_soft[idx]
        y_h = int(self.y_hard[idx])
        w_s = float(self.sample_weights[idx])
        src_idx = int(self.indices[idx])

        img_norm = preprocess_fer_image(raw_img, apply_clahe_flag=self.apply_clahe)
        img_norm = self._resize_if_needed(img_norm)
        tensor_img = torch.from_numpy(img_norm).unsqueeze(0).float()  # (1, H, W)

        if self.is_train:
            tensor_img = self.spatial_aug(tensor_img)
            tensor_img = self._apply_photometric_anti_overfit(tensor_img)
            if self.use_random_erasing:
                # Nếu bật bảo vệ lớp hiếm, KHÔNG xóa vùng mặt trên các lớp hiếm (Disgust+Contempt, Fear)
                if not (self.protect_rare_classes and (y_h in self.rare_classes)):
                    tensor_img = self.random_erasing(tensor_img)

        return {
            "image": tensor_img,
            "y_soft": torch.from_numpy(y_s).float(),
            "y_hard": torch.tensor(y_h, dtype=torch.long),
            "weight": torch.tensor(w_s, dtype=torch.float32),
            "index": torch.tensor(src_idx, dtype=torch.long),
        }


def generate_tencrop_tensor(
    raw_img_uint8: np.ndarray,
    img_size: int = 48,
    apply_clahe: bool = True,
) -> torch.Tensor:
    """
    Tạo 10 góc nhìn (Ten-Crop TTA) cho 1 bức ảnh:
    5 góc cắt (4 góc + 1 tâm sau khi đệm phản xạ 4 pixel) x 2 (bản gốc + bản lật ngang).
    Trả về Tensor kích thước (10, 1, img_size, img_size).
    """
    img_norm = preprocess_fer_image(raw_img_uint8, apply_clahe_flag=apply_clahe)
    pad = 4
    padded = np.pad(img_norm, ((pad, pad), (pad, pad)), mode="reflect")
    h_p, w_p = padded.shape  # 56 x 56
    crop_h, crop_w = 48, 48

    crops_5 = [
        padded[0:crop_h, 0:crop_w],                                    # Top-Left
        padded[0:crop_h, w_p - crop_w:w_p],                            # Top-Right
        padded[h_p - crop_h:h_p, 0:crop_w],                            # Bottom-Left
        padded[h_p - crop_h:h_p, w_p - crop_w:w_p],                    # Bottom-Right
        padded[pad:pad + crop_h, pad:pad + crop_w],                    # Center
    ]

    crops_10 = []
    for c in crops_5:
        c_resized = (
            cv2.resize(c, (img_size, img_size), interpolation=cv2.INTER_CUBIC)
            if img_size != 48
            else c
        )
        crops_10.append(c_resized)
        crops_10.append(np.fliplr(c_resized).copy())

    arr_10 = np.stack(crops_10, axis=0)[:, None, :, :]  # (10, 1, img_size, img_size)
    return torch.from_numpy(arr_10).float()


def mixup_soft_batch(
    images: torch.Tensor,
    y_soft: torch.Tensor,
    y_hard: torch.Tensor,
    sample_weights: torch.Tensor,
    alpha: float = 0.30,
    p: float = 0.50,
    protect_rare_classes: bool = True,
    rare_classes: Sequence[int] = (5, 6),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Mixup trên phân phối nhãn mềm (Zhang et al., ICLR 2018 - arXiv:1710.09412).
    Khi protect_rare_classes=True, các mẫu thuộc rare_classes giữ nguyên lam=1.0 (không bị pha loãng).
    """
    if alpha <= 0.0 or np.random.rand() > p:
        return images, y_soft, sample_weights

    batch_size = images.size(0)
    device = images.device
    perm = torch.randperm(batch_size, device=device)

    lam_scalar = float(np.random.beta(alpha, alpha))
    lam_scalar = max(lam_scalar, 1.0 - lam_scalar)
    lam = torch.full((batch_size, 1, 1, 1), lam_scalar, dtype=images.dtype, device=device)

    if protect_rare_classes and len(rare_classes) > 0:
        rare_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
        for rc in rare_classes:
            rare_mask |= (y_hard == int(rc))
        lam[rare_mask] = 1.0

    lam_flat = lam.view(batch_size, 1)
    mixed_images = lam * images + (1.0 - lam) * images[perm]
    mixed_y_soft = lam_flat * y_soft + (1.0 - lam_flat) * y_soft[perm]
    mixed_weights = lam_flat.squeeze(1) * sample_weights + (1.0 - lam_flat.squeeze(1)) * sample_weights[perm]
    return mixed_images, mixed_y_soft, mixed_weights


def create_dataloaders(
    data_dict: Dict[str, Any],
    img_size: int = 48,
    batch_size: int = 64,
    num_workers: int = 2,
    use_balanced_sampler: bool = True,
    oversample_alpha: float = 0.45,
    protect_rare_classes: bool = True,
    use_random_erasing: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Khởi tạo bộ DataLoader cho Train, Val và Test.
    """
    rare_classes = data_dict.get("rare_classes", (5, 6))
    num_classes = data_dict.get("num_classes", 7)

    train_dataset = FERPlusDataset(
        images=data_dict["X_train"],
        y_soft=data_dict["y_soft_train"],
        y_hard=data_dict["y_hard_train"],
        sample_weights=data_dict["w_train"],
        indices=data_dict["train_indices"],
        is_train=True,
        img_size=img_size,
        protect_rare_classes=protect_rare_classes,
        rare_classes=rare_classes,
        use_random_erasing=use_random_erasing,
    )

    val_dataset = FERPlusDataset(
        images=data_dict["X_val"],
        y_soft=data_dict["y_soft_val"],
        y_hard=data_dict["y_hard_val"],
        sample_weights=data_dict["w_val"],
        indices=data_dict["val_indices"],
        is_train=False,
        img_size=img_size,
        protect_rare_classes=False,
        rare_classes=rare_classes,
        use_random_erasing=False,
    )

    test_dataset = FERPlusDataset(
        images=data_dict["X_test"],
        y_soft=data_dict["y_soft_test"],
        y_hard=data_dict["y_hard_test"],
        sample_weights=None,
        indices=data_dict["test_indices"],
        is_train=False,
        img_size=img_size,
        protect_rare_classes=False,
        rare_classes=rare_classes,
        use_random_erasing=False,
    )

    g = torch.Generator()
    g.manual_seed(int(seed))

    if use_balanced_sampler and oversample_alpha > 0.0:
        class_w = compute_smooth_class_weights(
            data_dict["y_hard_train"],
            num_classes=num_classes,
            power=0.25,
            max_ratio=3.0,
        )
        per_sample_class_w = class_w[data_dict["y_hard_train"]]
        sampler_weights = np.power(per_sample_class_w, oversample_alpha) * (
            0.70 + 0.30 * data_dict["w_train"]
        )
        sampler = WeightedRandomSampler(
            weights=torch.from_numpy(sampler_weights).double(),
            num_samples=len(train_dataset),
            replacement=True,
            generator=g,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=g,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )

    # DataLoader cho Stage 2 (Fine-tuning ranh giới phân loại: tắt Sampler, tắt RandomErasing)
    train_stage2_dataset = FERPlusDataset(
        images=data_dict["X_train"],
        y_soft=data_dict["y_soft_train"],
        y_hard=data_dict["y_hard_train"],
        sample_weights=data_dict["w_train"],
        indices=data_dict["train_indices"],
        is_train=True,
        img_size=img_size,
        protect_rare_classes=protect_rare_classes,
        rare_classes=rare_classes,
        use_random_erasing=False,
    )
    train_stage2_loader = DataLoader(
        train_stage2_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return {
        "train_loader": train_loader,
        "train_stage2_loader": train_stage2_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
    }
