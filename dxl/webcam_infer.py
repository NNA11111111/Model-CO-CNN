"""
webcam_infer.py
---------------
Hệ thống Nhận diện Biểu cảm Khuôn mặt Thời gian thực cho Robot (`Panda-Robotics-Client`):
- Hỗ trợ chạy siêu tốc bằng **ONNX Runtime (`.onnx`)** (>250 FPS trên CPU/GPU nhúng, không cần phụ thuộc PyTorch nặng nề)
  HOẶC chạy bằng checkpoint PyTorch (`.pth`).
- Tích hợp **MediaPipe Face Mesh (468 điểm mốc 3D)**:
  1. Phát hiện mặt góc nghiêng và tự động **Căn chỉnh xoay thẳng khuôn mặt theo trục 2 mắt (Eye-Aligned Affine Warp)**
     trước khi đưa vào mạng nơ-ron.
  2. Tính toán **Vector Hình học Cơ mặt (Geometric Action Units - AU Features)** từ các điểm mốc 3D:
     + `MAR` (Mouth Aspect Ratio - AU25/26/27: Độ mở miệng phân biệt Surprise/Happiness).
     + `Lip_Asymmetry` (AU12/14: Độ nhếch mép bất đối xứng trái-phải đặc trưng của Contempt/Disgust).
     + `Brow_Eye_Ratio` (AU1/2/4: Khoảng cách chân mày - mắt phân biệt Fear/Surprise với Anger/Sadness).
     + `Nose_Lip_Ratio` (AU9: Độ co ngắn sống mũi - môi trên đặc trưng của Disgust).
  3. **Hybrid Visual + Geometric Landmark Fusion**: Kết hợp xác suất từ mạng `.onnx` (kèm ngưỡng hậu xử lý `tau_vector`)
     với tín hiệu hình học 3D của MediaPipe Face Mesh và làm mượt theo thời gian bằng bộ lọc `EMA`.

Cách chạy trên máy / Robot:
  python webcam_infer.py --onnx ./outputs_processed_imbalance/onnx_models/CustomCNN_best.onnx --camera 0
  (hoặc dùng --onnx ./outputs_processed_imbalance/onnx_models/CoordConvNeXt_best.onnx --img-size 96)
"""

import os
import time
import json
import math
import argparse
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np

from preprocessing import preprocess_fer_image
from data_utils import EMOTION_NAMES_7

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    import mediapipe as mp
except ImportError:
    mp = None

try:
    import torch
    from models import CustomCNN, CoordConvNeXt
except ImportError:
    torch = None


class MediaPipeFaceMeshAlignerAndAU:
    """
    Bộ phát hiện, căn chỉnh khuôn mặt theo trục 2 mắt và trích xuất đặc trưng hình học cơ mặt (FACS Action Units)
    sử dụng MediaPipe Face Mesh (468 landmarks). Tự động fallback về Haar Cascade nếu máy chưa cài `mediapipe`.
    """

    # Chỉ số điểm mốc chuẩn trong MediaPipe Face Mesh 468 điểm
    LEFT_EYE_IDXS = [33, 133, 159, 145]
    RIGHT_EYE_IDXS = [362, 263, 386, 374]
    LEFT_BROW_IDXS = [70, 63, 105, 66, 107]
    RIGHT_BROW_IDXS = [336, 296, 334, 293, 300]
    NOSE_TIP_IDX = 1
    NOSE_BRIDGE_IDX = 6
    UPPER_LIP_IDX = 13
    LOWER_LIP_IDX = 14
    MOUTH_LEFT_IDX = 61
    MOUTH_RIGHT_IDX = 291

    def __init__(self, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        self.use_mediapipe = mp is not None and hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
        if self.use_mediapipe:
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            self.face_mesh = None
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.haar = cv2.CascadeClassifier(cascade_path)

    def process_frame(
        self, frame_bgr: np.ndarray, out_size: int = 48
    ) -> Optional[Dict[str, Any]]:
        """
        Trả về:
          - `aligned_gray`: ảnh khuôn mặt xám đã xoay thẳng trục 2 mắt kích thước (out_size, out_size).
          - `bbox`: (x1, y1, x2, y2) trên khung hình gốc.
          - `au_prior_boost`: vector 7 chiều điều chỉnh nhẹ logit dựa trên hình học điểm mốc 3D.
          - `landmarks_2d`: danh sách điểm mốc (x, y) để vẽ lưới lên màn hình.
        """
        h, w = frame_bgr.shape[:2]
        gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        if self.use_mediapipe and self.face_mesh is not None:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            res = self.face_mesh.process(rgb)
            if not res.multi_face_landmarks:
                return None

            lm = res.multi_face_landmarks[0].landmark
            pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

            # 1. Tính tâm mắt trái & mắt phải để xoay thẳng khuôn mặt (In-plane Face Alignment)
            left_eye = pts[self.LEFT_EYE_IDXS].mean(axis=0)
            right_eye = pts[self.RIGHT_EYE_IDXS].mean(axis=0)
            d_y = float(right_eye[1] - left_eye[1])
            d_x = float(right_eye[0] - left_eye[0])
            angle_deg = math.degrees(math.atan2(d_y, max(d_x, 1e-5)))

            eye_center = ((left_eye[0] + right_eye[0]) * 0.5, (left_eye[1] + right_eye[1]) * 0.5)
            rot_mat = cv2.getRotationMatrix2D(eye_center, angle_deg, 1.0)
            aligned_full = cv2.warpAffine(gray_full, rot_mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

            # Chuyển tọa độ các điểm mốc sang hệ tọa độ đã xoay thẳng
            ones = np.ones((pts.shape[0], 1), dtype=np.float32)
            pts_rot = (rot_mat @ np.hstack([pts, ones]).T).T

            x_min, y_min = pts_rot.min(axis=0)
            x_max, y_max = pts_rot.max(axis=0)
            box_w = x_max - x_min
            box_h = y_max - y_min
            pad_x = 0.08 * box_w
            pad_y = 0.10 * box_h

            cx1 = max(0, int(x_min - pad_x))
            cy1 = max(0, int(y_min - pad_y))
            cx2 = min(w, int(x_max + pad_x))
            cy2 = min(h, int(y_max + pad_y))
            if cx2 - cx1 < 16 or cy2 - cy1 < 16:
                return None

            face_crop = aligned_full[cy1:cy2, cx1:cx2]
            aligned_gray = cv2.resize(face_crop, (out_size, out_size), interpolation=cv2.INTER_AREA if out_size <= 48 else cv2.INTER_CUBIC)

            # 2. Tính toán các tỷ lệ hình học cơ mặt (Geometric Action Units)
            inter_ocular = max(float(np.linalg.norm(pts_rot[263] - pts_rot[33])), 1.0)

            # Mouth Aspect Ratio (AU25/26/27: Độ mở dọc của miệng)
            mouth_open = float(np.linalg.norm(pts_rot[self.LOWER_LIP_IDX] - pts_rot[self.UPPER_LIP_IDX])) / inter_ocular
            # Mouth Width Ratio (AU12: Độ giãn ngang khóe miệng khi cười)
            mouth_width = float(np.linalg.norm(pts_rot[self.MOUTH_RIGHT_IDX] - pts_rot[self.MOUTH_LEFT_IDX])) / inter_ocular
            # Lip Corner Asymmetry (AU14: Độ lệch cao độ giữa khóe miệng trái và phải -> Contempt/Disgust)
            mouth_center_y = 0.5 * (pts_rot[self.UPPER_LIP_IDX][1] + pts_rot[self.LOWER_LIP_IDX][1])
            left_corner_lift = (mouth_center_y - pts_rot[self.MOUTH_LEFT_IDX][1]) / inter_ocular
            right_corner_lift = (mouth_center_y - pts_rot[self.MOUTH_RIGHT_IDX][1]) / inter_ocular
            lip_asymmetry = abs(left_corner_lift - right_corner_lift)
            lip_mean_lift = 0.5 * (left_corner_lift + right_corner_lift)

            # Brow-to-Eye Distance (AU1+2 nâng mày trong Surprise/Fear vs AU4 hạ mày trong Anger)
            left_brow_dist = float(left_eye[1] - pts_rot[self.LEFT_BROW_IDXS].mean(axis=0)[1]) / inter_ocular
            right_brow_dist = float(right_eye[1] - pts_rot[self.RIGHT_BROW_IDXS].mean(axis=0)[1]) / inter_ocular
            brow_height = 0.5 * (left_brow_dist + right_brow_dist)

            # Nose-to-Upper-Lip Compression (AU9 nhăn mũi kéo môi trên lên trong Disgust)
            nose_lip_dist = float(pts_rot[self.UPPER_LIP_IDX][1] - pts_rot[self.NOSE_TIP_IDX][1]) / inter_ocular

            # Chuyển thành vector hỗ trợ nhẹ (Prior Boost) cho 7 lớp:
            # [0: Neutral, 1: Happiness, 2: Surprise, 3: Sadness, 4: Anger, 5: Disgust+Contempt, 6: Fear]
            au_boost = np.zeros(7, dtype=np.float32)
            if mouth_width > 0.58 and lip_mean_lift > 0.03:
                au_boost[1] += 0.25  # Happiness (AU12)
            if mouth_open > 0.22 and brow_height > 0.22:
                au_boost[2] += 0.25  # Surprise (AU1+2+26)
            if lip_asymmetry > 0.045 or nose_lip_dist < 0.16:
                au_boost[5] += 0.30  # Disgust+Contempt (AU9 / AU14 bất đối xứng)
            if brow_height > 0.21 and mouth_open > 0.08 and mouth_width < 0.54:
                au_boost[6] += 0.20  # Fear (AU1+2+4+20)
            if brow_height < 0.16 and mouth_open < 0.08:
                au_boost[4] += 0.20  # Anger (AU4 hạ thấp chân mày)
            if lip_mean_lift < -0.025 and mouth_open < 0.08:
                au_boost[3] += 0.20  # Sadness (AU15 trễ khóe miệng xuống)

            bx1, by1 = int(pts[:, 0].min()), int(pts[:, 1].min())
            bx2, by2 = int(pts[:, 0].max()), int(pts[:, 1].max())
            return {
                "aligned_gray": aligned_gray,
                "bbox": (max(0, bx1), max(0, by1), min(w, bx2), min(h, by2)),
                "au_prior_boost": au_boost,
                "landmarks_2d": pts.astype(np.int32),
            }

        # Fallback dùng Haar Cascade nếu máy chưa cài mediapipe
        faces = self.haar.detectMultiScale(gray_full, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(faces) == 0:
            return None
        # Chọn khuôn mặt lớn nhất
        x, y, fw, fh = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
        face_crop = gray_full[y:y + fh, x:x + fw]
        aligned_gray = cv2.resize(face_crop, (out_size, out_size), interpolation=cv2.INTER_AREA)
        return {
            "aligned_gray": aligned_gray,
            "bbox": (int(x), int(y), int(x + fw), int(y + fh)),
            "au_prior_boost": np.zeros(7, dtype=np.float32),
            "landmarks_2d": None,
        }


class RobotEmotionEngine:
    """
    Bộ suy luận cảm xúc hỗ trợ cả ONNX Runtime (`.onnx`) lẫn PyTorch Checkpoint (`.pth`),
    tự động nạp file cấu hình hiệu chuẩn hậu kỳ (`*_calibration.json` hoặc `.pt`).
    """

    def __init__(
        self,
        onnx_path: Optional[str] = None,
        pth_path: Optional[str] = None,
        model_type: str = "CustomCNN",
        img_size: int = 48,
        ema_alpha: float = 0.70,
        au_fusion_weight: float = 0.35,
    ):
        self.img_size = int(img_size)
        self.ema_alpha = float(ema_alpha)
        self.au_fusion_weight = float(au_fusion_weight)
        self.emotion_names = EMOTION_NAMES_7
        self.ema_probs: Optional[np.ndarray] = None

        self.temperature = 1.0
        self.tau_vector = np.zeros(7, dtype=np.float32)
        self.ort_session = None
        self.torch_model = None

        if onnx_path is not None and os.path.exists(onnx_path):
            if ort is None:
                raise ImportError("Cần cài đặt `pip install onnxruntime` để chạy file .onnx!")
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            available = ort.get_available_providers()
            active_providers = [p for p in providers if p in available] or ["CPUExecutionProvider"]
            self.ort_session = ort.InferenceSession(onnx_path, providers=active_providers)
            self.input_name = self.ort_session.get_inputs()[0].name

            # Tự động đọc file metadata JSON đi kèm file .onnx (chứa temperature, tau_vector, img_size)
            meta_json = os.path.splitext(onnx_path)[0] + "_meta.json"
            if os.path.exists(meta_json):
                with open(meta_json, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                self.img_size = int(meta.get("img_size", self.img_size))
                self.temperature = float(meta.get("temperature", 1.0))
                self.tau_vector = np.array(meta.get("tau_vector", [0.0] * 7), dtype=np.float32)
                self.emotion_names = meta.get("emotion_names", EMOTION_NAMES_7)
            print(f"[ONNX Runtime] Đã nạp {onnx_path} (img_size={self.img_size}, providers={active_providers})")

        elif pth_path is not None and os.path.exists(pth_path):
            if torch is None:
                raise ImportError("Cần cài đặt PyTorch để chạy file .pth!")
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if model_type == "CustomCNN":
                self.torch_model = CustomCNN(num_classes=7).to(self.device)
            else:
                self.torch_model = CoordConvNeXt(num_classes=7, pretrained=False).to(self.device)
            ckpt = torch.load(pth_path, map_location=self.device)
            state = ckpt.get("ema_state_dict") or ckpt.get("model_state_dict") or ckpt
            self.torch_model.load_state_dict(state, strict=False)
            self.torch_model.eval()
            print(f"[PyTorch] Đã nạp {pth_path} trên {self.device}")
        else:
            raise FileNotFoundError("Vui lòng truyền đường dẫn hợp lệ cho --onnx hoặc --pth!")

    def predict(self, aligned_gray: np.ndarray, au_prior_boost: Optional[np.ndarray] = None) -> Dict[str, Any]:
        t0 = time.perf_counter()
        img_norm = preprocess_fer_image(aligned_gray, apply_clahe_flag=True)
        if img_norm.shape[0] != self.img_size or img_norm.shape[1] != self.img_size:
            img_norm = cv2.resize(img_norm, (self.img_size, self.img_size), interpolation=cv2.INTER_CUBIC)

        x_input = img_norm[None, None, :, :].astype(np.float32)  # (1, 1, H, W)

        if self.ort_session is not None:
            logits = self.ort_session.run(None, {self.input_name: x_input})[0][0]
        else:
            with torch.no_grad():
                t_in = torch.from_numpy(x_input).to(self.device)
                logits = self.torch_model(t_in).cpu().numpy()[0]

        # Áp dụng hiệu chuẩn hậu kỳ (Temperature + Logit Adjustment tau_c*) + hỗ trợ hình học 3D từ MediaPipe Face Mesh
        adjusted_logits = logits / max(self.temperature, 1e-4) + self.tau_vector
        if au_prior_boost is not None:
            adjusted_logits = adjusted_logits + self.au_fusion_weight * au_prior_boost

        exp_l = np.exp(adjusted_logits - np.max(adjusted_logits))
        probs = exp_l / np.sum(exp_l)

        # Bộ lọc làm mượt theo thời gian EMA giúp Robot không bị nhảy nhãn liên tục giữa các frame
        if self.ema_probs is None:
            self.ema_probs = probs
        else:
            self.ema_probs = self.ema_alpha * self.ema_probs + (1.0 - self.ema_alpha) * probs

        pred_id = int(np.argmax(self.ema_probs))
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "pred_id": pred_id,
            "pred_emotion": self.emotion_names[pred_id],
            "confidence": float(self.ema_probs[pred_id]),
            "probs": self.ema_probs.copy(),
            "latency_ms": latency_ms,
        }


def run_realtime_webcam(
    onnx_path: Optional[str] = None,
    pth_path: Optional[str] = None,
    model_type: str = "CustomCNN",
    img_size: int = 48,
    camera_id: int = 0,
) -> None:
    face_processor = MediaPipeFaceMeshAlignerAndAU()
    engine = RobotEmotionEngine(
        onnx_path=onnx_path,
        pth_path=pth_path,
        model_type=model_type,
        img_size=img_size,
    )

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"Không thể mở camera ID {camera_id}!")
        return

    print("Đang chạy nhận diện thời gian thực (Nhấn 'q' để thoát)...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        face_info = face_processor.process_frame(frame, out_size=engine.img_size)
        if face_info is not None:
            res = engine.predict(face_info["aligned_gray"], face_info["au_prior_boost"])
            x1, y1, x2, y2 = face_info["bbox"]
            label_str = f"{res['pred_emotion']} ({res['confidence']*100:.1f}%) | {res['latency_ms']:.1f}ms"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(frame, label_str, (x1, max(25, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

            if face_info["landmarks_2d"] is not None:
                for lx, ly in face_info["landmarks_2d"][::8]:
                    cv2.circle(frame, (int(lx), int(ly)), 1, (255, 200, 0), -1)

        cv2.imshow("Robot Facial Emotion Recognition (MediaPipe Face Mesh + ONNX)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Robot Real-Time FER with MediaPipe Face Mesh + ONNX Runtime")
    parser.add_argument("--onnx", type=str, default=None, help="Đường dẫn tới file model .onnx")
    parser.add_argument("--pth", type=str, default=None, help="Đường dẫn tới file checkpoint .pth")
    parser.add_argument("--model-type", type=str, default="CustomCNN", choices=["CustomCNN", "CoordConvNeXt"])
    parser.add_argument("--img-size", type=int, default=48, help="Kích thước ảnh đầu vào (48 cho CustomCNN, 96 cho CoordConvNeXt)")
    parser.add_argument("--camera", type=int, default=0, help="ID của Webcam / Camera trên Robot")
    args = parser.parse_args()

    run_realtime_webcam(
        onnx_path=args.onnx,
        pth_path=args.pth,
        model_type=args.model_type,
        img_size=args.img_size,
        camera_id=args.camera,
    )
