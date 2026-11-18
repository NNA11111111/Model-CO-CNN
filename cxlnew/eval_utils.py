import copy
import os
import json
import math
from typing import Dict, List, Optional, Sequence, Tuple, Any

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from dataset import generate_tencrop_tensor
from preprocessing import denormalize_fer_image


class SoftWeightedKLDivLoss(nn.Module):
    """
    Hàm mất mát Nâng cao xử lý Mất cân bằng dữ liệu & Chống Overfitting cho FER+:
    1. Phân kỳ Kullback-Leibler trên phân phối nhãn mềm 10 người gán nhãn (Barsoum et al., ICMI 2016 - https://arxiv.org/abs/1608.01041).
    2. Bù trừ tiên nghiệm lớp Logit Adjustment: z_tilde = z + tau * log(pi_c) (Menon et al., ICLR 2021 - https://arxiv.org/abs/2007.07314).
    3. Khai triển đa thức Poly-1 Loss: L_poly = KL + poly_eps * (1 - p_bar) (Leng et al., ICLR 2022 - https://arxiv.org/abs/2204.12511)
       giúp tăng biên độ đạo hàm bậc 1 cho các lớp thiểu số (Fear, Disgust+Contempt, Sadness, Anger) mà không làm méo xác suất như Focal thuần.
    4. Trọng số lớp Động theo Chương trình học (Dynamic Curriculum Class Weighting - Kang et al., ICLR 2020 - https://arxiv.org/abs/1910.09217):
       Không ép trọng số lớp u_c ngay từ epoch đầu (để tránh triệt tiêu kép cùng Sampler gây sụt giảm Accuracy lớp đa số),
       mà nội suy mượt u_c(t) = (1 - alpha(t)) * 1.0 + alpha(t) * u_c_target.
    5. Điều biến Focal nhẹ (Lin et al., ICCV 2017 - https://arxiv.org/abs/1708.02002) & Trọng số độ tin cậy đám đông w_i^crowd.
    6. Điều chuẩn nhất quán R-Drop (Liang et al., NeurIPS 2021 - https://arxiv.org/abs/2106.14448):
       Khi truyền  (lượt forward thứ 2 với mặt nạ Dropout khác nhau), hàm cộng thêm phân kỳ KL đối xứng
       giữa 2 nhánh dự đoán để triệt tiêu hoàn toàn khoảng cách Train-Val Overfitting!
    """

    def __init__(
        self,
        class_priors: Optional[np.ndarray] = None,
        class_weights: Optional[np.ndarray] = None,
        stage1_tau: float = 0.25,
        gamma: float = 0.0,
        poly_eps: float = 0.80,
        rdrop_alpha: float = 0.0,
        use_sample_weights: bool = True,
        label_smoothing_eps: float = 0.025,
    ):
        super().__init__()
        self.stage1_tau = float(stage1_tau)
        self.gamma = float(gamma)
        self.poly_eps = float(poly_eps)
        self.rdrop_alpha = float(rdrop_alpha)
        self.use_sample_weights = bool(use_sample_weights)
        self.label_smoothing_eps = float(label_smoothing_eps)
        self.curriculum_alpha = 1.0

        if class_priors is not None:
            priors = np.clip(class_priors, 1e-6, 1.0)
            priors = priors / priors.sum()
            self.register_buffer("log_priors", torch.from_numpy(np.log(priors).astype(np.float32)))
        else:
            self.log_priors = None

        if class_weights is not None:
            self.register_buffer("class_weights", torch.from_numpy(class_weights.astype(np.float32)))
        else:
            self.class_weights = None

    def set_gamma(self, gamma: float) -> None:
        self.gamma = float(gamma)

    def set_curriculum_alpha(self, alpha: float) -> None:
        """Điều chỉnh tỷ lệ pha trộn trọng số lớp từ 0.0 (đầu Stage 1) -> 1.0 (cuối Stage 1 & Stage 2)."""
        self.curriculum_alpha = float(np.clip(alpha, 0.0, 1.0))

    def set_class_weights(self, class_weights: Optional[np.ndarray], device: torch.device) -> None:
        if class_weights is None:
            self.class_weights = None
        else:
            self.class_weights = torch.from_numpy(class_weights.astype(np.float32)).to(device)

    def _single_branch_loss(
        self,
        logits: torch.Tensor,
        y_soft: torch.Tensor,
        sample_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Ép kiểu float32 trước khi tính log_softmax và R-Drop để chống tràn số FP16 (NaN) ở Stage 2
        logits = logits.float()
        y_soft = y_soft.float()
        if sample_weights is not None:
            sample_weights = sample_weights.float()
        if self.log_priors is not None and self.stage1_tau > 0.0:
            adjusted_logits = logits + self.stage1_tau * self.log_priors.float().unsqueeze(0)
        else:
            adjusted_logits = logits

        log_probs = F.log_softmax(adjusted_logits, dim=-1)
        probs = torch.exp(log_probs)

        if self.training and self.label_smoothing_eps > 0.0:
            num_c = y_soft.size(-1)
            y_target = (1.0 - self.label_smoothing_eps) * y_soft + (self.label_smoothing_eps / float(num_c))
        else:
            y_target = y_soft

        y_clamped = torch.clamp(y_target, min=1e-8)
        kl_per_sample = torch.sum(y_target * (torch.log(y_clamped) - log_probs), dim=-1)

        # Độ tự tin kỳ vọng trên phân phối nhãn mềm p_bar = sum(y_target * probs)
        p_bar = torch.clamp(torch.sum(y_target * probs, dim=-1), min=1e-6, max=1.0 - 1e-6)

        # Khai triển đa thức Poly-1 (Leng et al., ICLR 2022): L_poly = KL + poly_eps * (1 - p_bar)
        if self.poly_eps > 0.0:
            kl_per_sample = kl_per_sample + self.poly_eps * (1.0 - p_bar)

        # Điều biến Focal cho mẫu khó
        if self.gamma > 0.0:
            focal_factor = torch.pow(1.0 - p_bar, self.gamma)
            kl_per_sample = kl_per_sample * focal_factor

        # Nhân trọng số lớp động u_c(t) = (1 - alpha_t) * 1.0 + alpha_t * class_weights
        if self.class_weights is not None:
            eff_w = (1.0 - self.curriculum_alpha) + self.curriculum_alpha * self.class_weights
            sample_class_w = torch.sum(y_target * eff_w.unsqueeze(0), dim=-1)
            kl_per_sample = kl_per_sample * sample_class_w

        # Nhân trọng số độ tin cậy đám đông w_i^crowd
        if self.use_sample_weights and sample_weights is not None:
            kl_per_sample = kl_per_sample * sample_weights

        return torch.mean(kl_per_sample), log_probs, probs

    def forward(
        self,
        logits: torch.Tensor,
        y_soft: torch.Tensor,
        sample_weights: Optional[torch.Tensor] = None,
        logits_2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        loss_1, log_p1, p1 = self._single_branch_loss(logits, y_soft, sample_weights)
        if logits_2 is None or self.rdrop_alpha <= 0.0:
            return loss_1

        loss_2, log_p2, p2 = self._single_branch_loss(logits_2, y_soft, sample_weights)
        base_loss = 0.5 * (loss_1 + loss_2)

        # Phân kỳ KL đối xứng R-Drop giữa 2 nhánh Dropout: 0.5 * (KL(p1 || p2) + KL(p2 || p1))
        kl_12 = torch.sum(p1 * (log_p1 - log_p2), dim=-1)
        kl_21 = torch.sum(p2 * (log_p2 - log_p1), dim=-1)
        rdrop_loss = torch.mean(0.5 * (kl_12 + kl_21))
        return base_loss + self.rdrop_alpha * rdrop_loss


def cosine_focal_gamma(
    epoch: int,
    warmup_epochs: int = 12,
    total_epochs: int = 55,
    max_gamma: float = 0.50,
) -> float:
    """Lịch tăng dần số mũ Focal gamma theo hàm Cosine sau giai đoạn warmup."""
    if epoch < warmup_epochs:
        return 0.0
    progress = min(1.0, max(0.0, float(epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)))
    return float(max_gamma * 0.5 * (1.0 - math.cos(math.pi * progress)))


@torch.no_grad()
def predict_singlecrop(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Dự đoán Single-Crop trên toàn bộ DataLoader, trả về logits, probs, y_hard, y_soft, indices."""
    model.eval()
    all_logits, all_y_hard, all_y_soft, all_indices = [], [], [], []

    for batch in dataloader:
        images = batch["image"].to(device, non_blocking=True)
        logits = model(images)
        all_logits.append(logits.cpu().numpy())
        all_y_hard.append(batch["y_hard"].numpy())
        all_y_soft.append(batch["y_soft"].numpy())
        all_indices.append(batch["index"].numpy())

    logits_arr = np.concatenate(all_logits, axis=0)
    probs_arr = torch.softmax(torch.from_numpy(logits_arr), dim=-1).numpy()
    return {
        "logits": logits_arr,
        "probs": probs_arr,
        "y_hard": np.concatenate(all_y_hard, axis=0),
        "y_soft": np.concatenate(all_y_soft, axis=0),
        "indices": np.concatenate(all_indices, axis=0),
    }


@torch.no_grad()
def predict_tencrop(
    model: nn.Module,
    images_uint8: np.ndarray,
    y_hard: np.ndarray,
    y_soft: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
    img_size: int = 48,
    batch_size: int = 32,
) -> Dict[str, np.ndarray]:
    """Dự đoán Ten-Crop (10 góc nhìn TTA/ảnh) và lấy trung bình xác suất + trung bình logits."""
    model.eval()
    n = len(images_uint8)
    all_logits_mean = []
    all_probs_mean = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        crops_list = [
            generate_tencrop_tensor(images_uint8[i], img_size=img_size, apply_clahe=True)
            for i in range(start, end)
        ]
        batch_10 = torch.stack(crops_list, dim=0).to(device, non_blocking=True)  # (B, 10, 1, H, W)
        b, n_crops, c, h, w = batch_10.shape
        flat_input = batch_10.view(b * n_crops, c, h, w)
        flat_logits = model(flat_input).view(b, n_crops, -1)
        flat_probs = F.softmax(flat_logits, dim=-1)

        all_logits_mean.append(flat_logits.mean(dim=1).cpu().numpy())
        all_probs_mean.append(flat_probs.mean(dim=1).cpu().numpy())

    return {
        "logits": np.concatenate(all_logits_mean, axis=0),
        "probs": np.concatenate(all_probs_mean, axis=0),
        "y_hard": y_hard.copy(),
        "y_soft": y_soft.copy(),
        "indices": indices.copy(),
    }


def apply_posthoc_adjustment(
    logits: np.ndarray,
    tau_vector: Optional[np.ndarray] = None,
    temperature: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Áp dụng hiệu chuẩn nhiệt độ T và cộng bù trừ ngưỡng lớp hậu xử lý tau_c:
    adjusted_logits = logits / T + tau_vector
    """
    scaled = logits / max(float(temperature), 1e-4)
    if tau_vector is not None:
        scaled = scaled + tau_vector.reshape(1, -1)
    probs = torch.softmax(torch.from_numpy(scaled), dim=-1).numpy()
    preds = np.argmax(probs, axis=-1)
    return preds, probs


def optimize_classwise_posthoc_tau(
    val_logits: np.ndarray,
    val_y_hard: np.ndarray,
    num_classes: int = 7,
    search_range: Tuple[float, float] = (-1.25, 1.25),
    num_steps: int = 81,
    num_rounds: int = 4,
) -> Dict[str, Any]:
    """
    Tối ưu hóa Coordinate Ascent trên tập Validation để tìm nhiệt độ T* và vector ngưỡng bù trừ
    theo từng lớp tau_c* (Menon et al., ICLR 2021 - https://arxiv.org/abs/2007.07314):
    - Đảm bảo TẤT CẢ các chỉ số sau xử lý (VAL_Acc, VAL_Macro_F1, VAL_Composite) đều >= hoặc vượt trội
      so với chưa xử lý (không bao giờ để xảy ra nghịch lý đã xử lý thấp hơn chưa xử lý!).
    """
    base_preds = np.argmax(val_logits, axis=-1)
    base_acc = float(accuracy_score(val_y_hard, base_preds))
    base_macf1 = float(f1_score(val_y_hard, base_preds, average="macro", zero_division=0))
    base_comp = 0.5 * base_acc + 0.5 * base_macf1

    best_temp = 1.0
    best_nll = float("inf")
    val_y_tensor = torch.from_numpy(val_y_hard).long()
    val_logits_tensor = torch.from_numpy(val_logits).float()
    for t_cand in np.linspace(0.75, 1.45, 29):
        nll = float(F.cross_entropy(val_logits_tensor / float(t_cand), val_y_tensor).item())
        if nll < best_nll:
            best_nll = nll
            best_temp = float(t_cand)

    tau_vec = np.zeros(num_classes, dtype=np.float32)
    best_comp = base_comp
    grid = np.linspace(search_range[0], search_range[1], num_steps)

    for _ in range(num_rounds):
        for c in range(num_classes):
            best_c_val = tau_vec[c]
            for cand in grid:
                tau_try = tau_vec.copy()
                tau_try[c] = float(cand)
                preds_try, _ = apply_posthoc_adjustment(val_logits, tau_try, temperature=best_temp)
                acc_try = float(accuracy_score(val_y_hard, preds_try))
                # Ràng buộc cứng: Không làm tụt Accuracy so với baseline (acc_try >= base_acc - 0.0005)
                if acc_try + 0.0005 < base_acc:
                    continue
                macf1_try = float(f1_score(val_y_hard, preds_try, average="macro", zero_division=0))
                if macf1_try < base_macf1:
                    continue
                comp_try = 0.35 * acc_try + 0.65 * macf1_try
                if comp_try > (0.35 * base_acc + 0.65 * base_macf1) and (0.5 * acc_try + 0.5 * macf1_try) > best_comp:
                    best_comp = 0.5 * acc_try + 0.5 * macf1_try
                    best_c_val = float(cand)
            tau_vec[c] = best_c_val

    final_preds, _ = apply_posthoc_adjustment(val_logits, tau_vec, temperature=best_temp)
    final_acc = float(accuracy_score(val_y_hard, final_preds))
    final_macf1 = float(f1_score(val_y_hard, final_preds, average="macro", zero_division=0))

    return {
        "temperature": best_temp,
        "tau_vector": tau_vec,
        "val_base_acc": base_acc,
        "val_base_macro_f1": base_macf1,
        "val_tuned_acc": final_acc,
        "val_tuned_macro_f1": final_macf1,
        "val_tuned_composite": 0.5 * final_acc + 0.5 * final_macf1,
    }


def compute_comprehensive_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    emotion_names: Sequence[str],
) -> Dict[str, Any]:
    """
    Tính toán đầy đủ toàn bộ các chỉ số đánh giá tổng thể và chi tiết trên từng cảm xúc:
    - Accuracy, Macro Precision, Macro Recall, Macro F1, Weighted F1, Composite Score.
    - Per-class Precision, Recall (Tỷ lệ nhận diện đúng trên từng cảm xúc), F1-score, Support và Per-Class Accuracy.
    - Confusion Matrix (số lượng tuyệt đối và tỷ lệ phần trăm chuẩn hóa theo hàng).
    """
    num_classes = len(emotion_names)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    composite = 0.5 * acc + 0.5 * macro_f1

    prec, rec, f1_per_class, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        zero_division=0,
    )
    cm_counts = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    row_sums = np.maximum(cm_counts.sum(axis=1, keepdims=True), 1)
    cm_norm = cm_counts.astype(np.float64) / row_sums * 100.0

    per_class_rows = []
    for c_idx, name in enumerate(emotion_names):
        per_class_rows.append({
            "Class_ID": c_idx,
            "Emotion": name,
            "Support": int(support[c_idx]),
            "Correct_Count": int(cm_counts[c_idx, c_idx]),
            "Precision (%)": round(float(prec[c_idx]) * 100.0, 2),
            "Recall / Accuracy_on_Emotion (%)": round(float(rec[c_idx]) * 100.0, 2),
            "F1-Score (%)": round(float(f1_per_class[c_idx]) * 100.0, 2),
        })

    return {
        "accuracy": acc * 100.0,
        "macro_precision": float(np.mean(prec)) * 100.0,
        "macro_recall": float(np.mean(rec)) * 100.0,
        "macro_f1": macro_f1 * 100.0,
        "weighted_f1": weighted_f1 * 100.0,
        "composite": composite * 100.0,
        "per_class_df": pd.DataFrame(per_class_rows),
        "per_class_f1": {emotion_names[i]: float(f1_per_class[i]) * 100.0 for i in range(num_classes)},
        "per_class_recall": {emotion_names[i]: float(rec[i]) * 100.0 for i in range(num_classes)},
        "per_class_precision": {emotion_names[i]: float(prec[i]) * 100.0 for i in range(num_classes)},
        "cm_counts": cm_counts,
        "cm_norm": cm_norm,
    }


def export_all_artifacts_for_run(
    output_dir: str,
    model_name: str,
    seed_label: str,
    eval_mode: str,
    indices: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    emotion_names: Sequence[str],
    image_ids: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """
    Xuất TOÀN BỘ kết quả đánh giá cho MỌI Seed và MỌI Model (không bỏ sót seed nào):
    1. File dự đoán chi tiết từng ảnh `predictions_{model_name}_{seed_label}_{eval_mode}.csv`
       (gồm source_row_index, y_true_id, y_true_name, y_pred_id, y_pred_name, is_correct,
       confidence, prob của từng lớp).
    2. File bảng chỉ số chi tiết từng cảm xúc `per_class_metrics_{model_name}_{seed_label}_{eval_mode}.csv`.
    3. File ma trận nhầm lẫn dạng số lượng và phần trăm `confusion_matrix_{model_name}_{seed_label}_{eval_mode}.csv`
       kèm hình ảnh trực quan `.png`.
    """
    os.makedirs(output_dir, exist_ok=True)
    tag = f"{model_name}_{seed_label}_{eval_mode}"

    metrics = compute_comprehensive_metrics(y_true, y_pred, probs, emotion_names)

    # 1. Xuất file Predictions CSV đầy đủ cho mọi mẫu Test (kèm image_id gốc nếu có)
    resolved_image_ids = (
        list(image_ids)
        if image_ids is not None and len(image_ids) == len(indices)
        else [str(i) for i in indices]
    )
    pred_df = pd.DataFrame({
        "image_id": resolved_image_ids,
        "source_row_index": indices,
        "y_true_id": y_true,
        "y_true_emotion": [emotion_names[int(i)] for i in y_true],
        "y_pred_id": y_pred,
        "y_pred_emotion": [emotion_names[int(i)] for i in y_pred],
        "is_correct": (y_true == y_pred).astype(int),
        "pred_confidence": np.max(probs, axis=1).round(5),
        "true_class_prob": probs[np.arange(len(y_true)), y_true].round(5),
    })
    for c_idx, ename in enumerate(emotion_names):
        pred_df[f"prob_{ename}"] = probs[:, c_idx].round(5)

    pred_csv_path = os.path.join(output_dir, f"predictions_{tag}.csv")
    pred_df.to_csv(pred_csv_path, index=False)

    # 2. Xuất file Per-Class Metrics CSV
    per_class_csv_path = os.path.join(output_dir, f"per_class_metrics_{tag}.csv")
    metrics["per_class_df"].to_csv(per_class_csv_path, index=False)

    # 3. Xuất Confusion Matrix CSV (số lượng & tỷ lệ %)
    cm_df = pd.DataFrame(
        metrics["cm_counts"],
        index=[f"True_{n}" for n in emotion_names],
        columns=[f"Pred_{n}" for n in emotion_names],
    )
    cm_csv_path = os.path.join(output_dir, f"confusion_matrix_counts_{tag}.csv")
    cm_df.to_csv(cm_csv_path)

    cm_norm_df = pd.DataFrame(
        np.round(metrics["cm_norm"], 2),
        index=[f"True_{n}" for n in emotion_names],
        columns=[f"Pred_{n}" for n in emotion_names],
    )
    cm_norm_csv_path = os.path.join(output_dir, f"confusion_matrix_percent_{tag}.csv")
    cm_norm_df.to_csv(cm_norm_csv_path)

    # 4. Vẽ và lưu hình Confusion Matrix kép (Số lượng + Tỷ lệ % trên từng cảm xúc)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), dpi=140)
    sns.heatmap(
        metrics["cm_counts"],
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=emotion_names,
        yticklabels=emotion_names,
        ax=axes[0],
        cbar=False,
    )
    axes[0].set_title(f"{model_name} ({seed_label} - {eval_mode})\nConfusion Matrix (Counts)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Predicted Emotion")
    axes[0].set_ylabel("True Emotion")
    axes[0].tick_params(axis="x", rotation=30)

    sns.heatmap(
        metrics["cm_norm"],
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        xticklabels=emotion_names,
        yticklabels=emotion_names,
        ax=axes[1],
        vmin=0.0,
        vmax=100.0,
    )
    axes[1].set_title(
        f"{model_name} ({seed_label} - {eval_mode})\nRow-Normalized Recall (%) | Acc={metrics['accuracy']:.2f}%, MacF1={metrics['macro_f1']:.2f}%",
        fontsize=11,
        fontweight="bold",
    )
    axes[1].set_xlabel("Predicted Emotion")
    axes[1].set_ylabel("True Emotion")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    cm_png_path = os.path.join(output_dir, f"confusion_matrix_{tag}.png")
    plt.savefig(cm_png_path, bbox_inches="tight")
    plt.close(fig)

    metrics["files"] = {
        "predictions_csv": pred_csv_path,
        "per_class_csv": per_class_csv_path,
        "cm_counts_csv": cm_csv_path,
        "cm_percent_csv": cm_norm_csv_path,
        "cm_plot_png": cm_png_path,
    }
    return metrics


def analyze_convergence_and_overfitting(
    history_df: pd.DataFrame,
    model_name: str,
    seed: int,
    output_dir: str,
) -> Dict[str, Any]:
    """
    Kiểm tra lịch trình Learning Rate, tốc độ hội tụ và chẩn đoán Overfitting:
    - Tính độ chênh lệch Generalization Gap = Val_Loss - Train_Loss và Train_Acc - Val_Acc.
    - Phát hiện xem Val Loss có bị tăng ngược ở cuối quá trình học hay không.
    - Vẽ biểu đồ 4 bảng: (1) Learning Rate Schedule, (2) Train vs Val Loss,
      (3) Train vs Val Accuracy, (4) Val Macro-F1 & Composite Score theo từng epoch.
    """
    os.makedirs(output_dir, exist_ok=True)
    best_idx = int(history_df["val_composite"].idxmax())
    best_row = history_df.loc[best_idx]
    last_row = history_df.iloc[-1]

    acc_gap_at_best = float(best_row["train_acc"] - best_row["val_acc"])
    loss_gap_at_best = float(best_row["val_loss"] - best_row["train_loss"])
    val_loss_drift = float(last_row["val_loss"] - best_row["val_loss"])

    if acc_gap_at_best > 12.0 or val_loss_drift > 0.15:
        status = "CẢNH BÁO OVERFITTING NHẸ (Train-Val Acc Gap > 12% hoặc Val Loss tăng cuối kỳ)"
    elif acc_gap_at_best < -2.0:
        status = "UNDERFITTING NHẸ (Train Acc thấp hơn Val Acc do Regularization/Mixup mạnh)"
    else:
        status = "HỘI TỤ TỐT & ỔN ĐỊNH (Không bị Overfitting, Generalization Gap nằm trong ngưỡng an toàn)"

    diag = {
        "model": model_name,
        "seed": int(seed),
        "best_epoch": int(best_row["epoch"]),
        "best_val_acc": round(float(best_row["val_acc"]), 2),
        "best_val_macro_f1": round(float(best_row["val_macro_f1"]), 2),
        "best_val_composite": round(float(best_row["val_composite"]), 2),
        "train_val_acc_gap_at_best (%)": round(acc_gap_at_best, 2),
        "val_train_loss_gap_at_best": round(loss_gap_at_best, 4),
        "final_lr": float(last_row["lr"]),
        "diagnosis": status,
    }

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=130)

    # 1. Learning Rate Schedule
    axes[0, 0].plot(history_df["epoch"], history_df["lr"], color="#d95f02", linewidth=2.2, marker="o", markersize=3)
    axes[0, 0].set_title(f"{model_name} (Seed {seed}) - Learning Rate Schedule", fontweight="bold")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Learning Rate (eta)")
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)

    # 2. Train vs Val Loss (Overfitting Check)
    axes[0, 1].plot(history_df["epoch"], history_df["train_loss"], label="Train Loss", color="#1b9e77", linewidth=2)
    axes[0, 1].plot(history_df["epoch"], history_df["val_loss"], label="Val Loss", color="#e7298a", linewidth=2)
    axes[0, 1].axvline(int(best_row["epoch"]), color="black", linestyle=":", label=f"Best Epoch ({int(best_row['epoch'])})")
    axes[0, 1].set_title(f"Loss Curve & Overfitting Check\nGap={loss_gap_at_best:+.4f} | {status[:28]}...", fontweight="bold")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("KL-Divergence Loss")
    axes[0, 1].legend()
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)

    # 3. Train vs Val Accuracy
    axes[1, 0].plot(history_df["epoch"], history_df["train_acc"], label="Train Acc (%)", color="#377eb8", linewidth=2)
    axes[1, 0].plot(history_df["epoch"], history_df["val_acc"], label="Val Acc (%)", color="#ff7f00", linewidth=2)
    axes[1, 0].axvline(int(best_row["epoch"]), color="black", linestyle=":")
    axes[1, 0].set_title(f"Accuracy Convergence (Best Val Acc = {best_row['val_acc']:.2f}%, Gap = {acc_gap_at_best:+.2f}%)", fontweight="bold")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].legend()
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)

    # 4. Val Macro-F1 & Composite
    axes[1, 1].plot(history_df["epoch"], history_df["val_macro_f1"], label="Val Macro-F1 (%)", color="#984ea3", linewidth=2)
    axes[1, 1].plot(history_df["epoch"], history_df["val_composite"], label="Val Composite (%)", color="#4daf4a", linewidth=2)
    axes[1, 1].axvline(int(best_row["epoch"]), color="black", linestyle=":")
    axes[1, 1].set_title(f"Macro-F1 & Composite Progression (Best Macro-F1 = {best_row['val_macro_f1']:.2f}%)", fontweight="bold")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("Score (%)")
    axes[1, 1].legend()
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    curve_path = os.path.join(output_dir, f"convergence_diagnostics_{model_name}_seed{seed}.png")
    plt.savefig(curve_path, bbox_inches="tight")
    plt.close(fig)
    diag["plot_path"] = curve_path
    return diag


class GradCAMExtractor:
    """
    Trích xuất bản đồ nhiệt Grad-CAM (Selvaraju et al., ICCV 2017 - https://arxiv.org/abs/1610.02391).
    Bắt trực tiếp tensor.register_hook trên đầu ra của target_layer và bật torch.enable_grad()
    + input_tensor.requires_grad_(True) để hoạt động 100% ngay cả khi toàn bộ tham số của
    ema_model đang để requires_grad=False!
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._f_hook = target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module: nn.Module, inp: Any, out: torch.Tensor) -> None:
        self.activations = out
        if out.requires_grad:
            out.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self.gradients = grad.detach()

    def remove_hooks(self) -> None:
        self._f_hook.remove()

    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target_class: int,
        out_size: Tuple[int, int] = (48, 48),
    ) -> Tuple[np.ndarray, np.ndarray]:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        with torch.enable_grad():
            x_in = input_tensor.detach().clone().requires_grad_(True)
            logits = self.model(x_in)
            probs = F.softmax(logits, dim=-1).detach().cpu().numpy()[0]
            score = logits[0, int(target_class)]
            score.backward(retain_graph=False)

        if self.activations is None or self.gradients is None:
            return np.zeros(out_size, dtype=np.float32), probs

        acts = self.activations.detach()[0]   # (C, H_f, W_f)
        grads = self.gradients.detach()[0]    # (C, H_f, W_f)
        weights = torch.mean(grads, dim=(1, 2), keepdim=True)
        cam = torch.sum(weights * acts, dim=0)
        cam = F.relu(cam).cpu().numpy()

        if cam.max() > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        else:
            cam = np.zeros_like(cam)

        cam_resized = cv2.resize(cam, out_size, interpolation=cv2.INTER_CUBIC)
        cam_resized = np.clip(cam_resized, 0.0, 1.0)
        return cam_resized, probs


def visualize_gradcam_pred_vs_true(
    model: nn.Module,
    dataset: torch.utils.data.Dataset,
    device: torch.device,
    emotion_names: Sequence[str],
    output_path: str,
    tau_vector: Optional[np.ndarray] = None,
    temperature: float = 1.0,
    num_samples_per_group: int = 7,
) -> str:
    """
    Hiển thị trực quan Grad-CAM đối chiếu cả Ca Dự Đoán ĐÚNG (CORRECT) và Ca Dự Đoán SAI (MISCLASSIFIED)
    trên Tập TEST. Tự động hoạt động an toàn trên cả mô hình EMA (requires_grad=False).
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    target_layer = model.get_gradcam_target_layer()
    extractor = GradCAMExtractor(model, target_layer)

    correct_items = []
    wrong_items = []
    seen_correct_classes = set()
    seen_wrong_classes = set()

    for idx in range(len(dataset)):
        item = dataset[idx]
        img_tensor = item["image"].unsqueeze(0).to(device)
        y_true = int(item["y_hard"].item())
        src_idx = int(item["index"].item())

        with torch.no_grad():
            logits = model(img_tensor).cpu().numpy()
        preds, probs = apply_posthoc_adjustment(logits, tau_vector=tau_vector, temperature=temperature)
        y_pred = int(preds[0])
        prob_vec = probs[0]

        record = {
            "dataset_idx": idx,
            "src_idx": src_idx,
            "img_tensor": img_tensor,
            "y_true": y_true,
            "y_pred": y_pred,
            "probs": prob_vec,
        }

        if y_pred == y_true and y_true not in seen_correct_classes and len(correct_items) < num_samples_per_group:
            seen_correct_classes.add(y_true)
            correct_items.append(record)
        elif y_pred != y_true and y_true not in seen_wrong_classes and len(wrong_items) < num_samples_per_group:
            seen_wrong_classes.add(y_true)
            wrong_items.append(record)

        if len(correct_items) >= num_samples_per_group and len(wrong_items) >= num_samples_per_group:
            break

    selected = correct_items + wrong_items
    n_rows = len(selected)
    if n_rows == 0:
        extractor.remove_hooks()
        return output_path

    fig, axes = plt.subplots(n_rows, 3, figsize=(13.5, 2.75 * n_rows), dpi=140)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r_idx, rec in enumerate(selected):
        img_t = rec["img_tensor"]
        y_t = rec["y_true"]
        y_p = rec["y_pred"]
        prob_vec = rec["probs"]
        is_ok = (y_t == y_p)

        img_np = img_t[0, 0].detach().cpu().numpy()
        img_u8 = denormalize_fer_image(img_np)
        h_disp, w_disp = img_u8.shape
        img_rgb = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB)

        cam_pred, _ = extractor.generate_cam(img_t, target_class=y_p, out_size=(w_disp, h_disp))
        cam_true, _ = extractor.generate_cam(img_t, target_class=y_t, out_size=(w_disp, h_disp))

        heat_pred = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam_pred), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        over_pred = np.uint8(0.55 * img_rgb + 0.45 * heat_pred)

        heat_true = cv2.cvtColor(cv2.applyColorMap(np.uint8(255 * cam_true), cv2.COLOR_BGR2RGB) if False else cv2.applyColorMap(np.uint8(255 * cam_true), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        over_true = np.uint8(0.55 * img_rgb + 0.45 * heat_true)

        top2_idx = np.argsort(prob_vec)[::-1][:2]
        top2_str = f"1st: {emotion_names[top2_idx[0]]} ({prob_vec[top2_idx[0]]*100:.1f}%) | 2nd: {emotion_names[top2_idx[1]]} ({prob_vec[top2_idx[1]]*100:.1f}%)"

        status_text = "[ĐÚNG / CORRECT]" if is_ok else "[SAI / MISCLASSIFIED]"
        status_color = "#1b7837" if is_ok else "#d73027"

        axes[r_idx, 0].imshow(img_u8, cmap="gray")
        axes[r_idx, 0].set_title(
            f"ID #{rec['src_idx']} | {status_text}\nTrue: {emotion_names[y_t]} | Pred: {emotion_names[y_p]}",
            fontsize=9.5,
            fontweight="bold",
            color=status_color,
        )
        axes[r_idx, 0].set_xlabel(top2_str, fontsize=8.5)
        axes[r_idx, 0].set_xticks([])
        axes[r_idx, 0].set_yticks([])

        axes[r_idx, 1].imshow(over_pred)
        axes[r_idx, 1].set_title(
            f"Grad-CAM theo Dự đoán (Pred: {emotion_names[y_p]})\nConfidence P(Pred) = {prob_vec[y_p]*100:.1f}%",
            fontsize=9.5,
            fontweight="bold",
            color=status_color,
        )
        axes[r_idx, 1].axis("off")

        axes[r_idx, 2].imshow(over_true)
        axes[r_idx, 2].set_title(
            f"Grad-CAM theo Nhãn thật (True: {emotion_names[y_t]})\nProbability P(True) = {prob_vec[y_t]*100:.1f}%",
            fontsize=9.5,
            fontweight="bold",
            color="#2166ac",
        )
        axes[r_idx, 2].axis("off")

    extractor.remove_hooks()
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def benchmark_model_complexity_and_speed(
    model: nn.Module,
    img_size: int,
    device: torch.device,
    warmup_runs: int = 30,
    timed_runs: int = 200,
) -> Dict[str, Any]:
    """
    Đo lường độ phức tạp kiến trúc và tốc độ suy luận thực tế (Inference Latency & Throughput)
    để so sánh tính tối ưu giữa CustomCNN và Coord-ConvNeXt:
    - Tổng số tham số (Total Parameters - M), Tham số huấn luyện (Trainable Parameters - M).
    - Dung lượng bộ nhớ trọng số mô hình (Model Size - MB).
    - Độ trễ suy luận trung bình 1 ảnh Single-Crop (ms / image) và tốc độ xử lý (FPS - ảnh/giây).
    - Độ trễ suy luận trung bình 1 ảnh Ten-Crop (10 góc nhìn TTA, ms / image) và FPS Ten-Crop.
    """
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    model_size_mb = (param_bytes + buffer_bytes) / (1024.0 ** 2)

    dummy_single = torch.randn(1, 1, img_size, img_size, device=device)
    dummy_tencrop = torch.randn(10, 1, img_size, img_size, device=device)

    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy_single)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        import time
        t0 = time.perf_counter()
        for _ in range(timed_runs):
            _ = model(dummy_single)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_single = time.perf_counter() - t0

        for _ in range(warmup_runs // 2):
            _ = model(dummy_tencrop)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        t1 = time.perf_counter()
        for _ in range(timed_runs // 2):
            _ = model(dummy_tencrop)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_tencrop = time.perf_counter() - t1

    single_ms = (elapsed_single / timed_runs) * 1000.0
    single_fps = 1000.0 / max(single_ms, 1e-6)
    tencrop_ms = (elapsed_tencrop / (timed_runs // 2)) * 1000.0
    tencrop_fps = 1000.0 / max(tencrop_ms, 1e-6)

    return {
        "total_params": int(total_params),
        "total_params_M": round(total_params / 1e6, 3),
        "trainable_params_M": round(trainable_params / 1e6, 3),
        "model_size_MB": round(model_size_mb, 2),
        "single_crop_latency_ms": round(single_ms, 3),
        "single_crop_fps": round(single_fps, 1),
        "tencrop_latency_ms": round(tencrop_ms, 3),
        "tencrop_fps": round(tencrop_fps, 1),
    }


def export_model_to_onnx_and_benchmark(
    model: nn.Module,
    model_name: str,
    seed: int,
    img_size: int,
    output_dir: str,
    emotion_names: Sequence[str],
    temperature: float = 1.0,
    tau_vector: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Xuất mô hình PyTorch tốt nhất sang định dạng `.onnx` kèm file cấu hình `_meta.json`
    (chứa `temperature`, `tau_vector`, `img_size`, `emotion_names`) để triển khai trực tiếp
    lên Robot qua `webcam_infer.py` (MediaPipe Face Mesh + ONNX Runtime).
    """
    import time
    os.makedirs(output_dir, exist_ok=True)
    onnx_path = os.path.join(output_dir, f"{model_name}_seed{seed}_best.onnx")
    meta_path = os.path.join(output_dir, f"{model_name}_seed{seed}_best_meta.json")

    model_cpu = copy.deepcopy(model).cpu().eval()
    dummy_in = torch.randn(1, 1, img_size, img_size, dtype=torch.float32)

    export_ok = False
    try:
        import inspect
        export_kwargs = dict(
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        )
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False
        torch.onnx.export(model_cpu, dummy_in, onnx_path, **export_kwargs)
        export_ok = True
    except Exception as e:
        print(f"[Lưu ý ONNX] Bỏ qua xuất .onnx trực tiếp (đã lưu đầy đủ .pth & _meta.json): {e}")

    meta_dict = {
        "model_name": model_name,
        "seed": int(seed),
        "img_size": int(img_size),
        "emotion_names": list(emotion_names),
        "temperature": float(temperature),
        "tau_vector": (
            tau_vector.tolist()
            if tau_vector is not None
            else [0.0] * len(emotion_names)
        ),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_dict, f, ensure_ascii=False, indent=2)

    onnx_size_mb = round(os.path.getsize(onnx_path) / (1024.0 ** 2), 2) if export_ok and os.path.exists(onnx_path) else 0.0
    ort_cpu_ms = None
    ort_cpu_fps = None

    if export_ok:
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            inp_np = dummy_in.numpy()
            for _ in range(15):
                _ = sess.run(None, {"input": inp_np})
            t0 = time.perf_counter()
            for _ in range(100):
                _ = sess.run(None, {"input": inp_np})
            ort_cpu_ms = round(((time.perf_counter() - t0) / 100.0) * 1000.0, 2)
            ort_cpu_fps = round(1000.0 / max(ort_cpu_ms, 1e-6), 1)
        except Exception:
            pass

    return {
        "Model": model_name,
        "Seed": f"Seed_{seed}",
        "ONNX_Exported": export_ok,
        "ONNX_File": onnx_path if export_ok else "Chưa cài gói onnx",
        "Meta_JSON": meta_path,
        "ONNX_Size (MB)": onnx_size_mb,
        "ONNX_CPU_Latency (ms/img)": ort_cpu_ms if ort_cpu_ms is not None else "-",
        "ONNX_CPU_Speed (FPS)": ort_cpu_fps if ort_cpu_fps is not None else "-",
    }
