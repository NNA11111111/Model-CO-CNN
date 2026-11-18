import copy
import math
from typing import List, Optional, Tuple, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError:
    timm = None


class ECABlock(nn.Module):
    """
    Efficient Channel Attention (Wang et al., CVPR 2020 - https://arxiv.org/abs/1910.03151).
    """

    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k_size = t if t % 2 else t + 1
        k_size = max(3, k_size)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        return self.sigmoid(y)


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Block (Hu et al., CVPR 2018 - https://arxiv.org/abs/1709.01507).
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid_c = max(channels // reduction, 8)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid_c, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_c, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return y


class SpatialMicroAttention(nn.Module):
    """
    Cổng chú ý không gian vi biểu cảm dựa trên CBAM (Woo et al., ECCV 2018 - https://arxiv.org/abs/1807.06521).
    """

    def __init__(self, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        concat = torch.cat([avg_out, max_out], dim=1)
        s = self.conv(concat)
        gate = 0.5 + 0.5 * s
        return x * gate


class FacialRegionPriorHead(nn.Module):
    """
    Mô-đun Phá Trần Bão Hòa 86-87% cho FER+:
    Kết hợp **Global Depthwise Convolution (`GDConv`)** của `MobileFaceNet` (Chen et al., CCBR 2018 -
    https://arxiv.org/abs/1804.07573) và **Anatomical Region-Prior Strip Pooling** lấy cảm hứng từ
    nhánh Landmark-Guided Attention của `POSTER` / `POSTER V2` (Zheng et al., ICCVW 2023 -
    https://arxiv.org/abs/2204.04083; Mao et al., 2023 - https://arxiv.org/abs/2301.12149):
    - Thay vì dùng Global Average Pooling (cộng trung bình mọi điểm ảnh làm mất vị trí giải phẫu),
      `GDConv` gán trọng số không gian học được riêng biệt cho từng tọa độ $(u, v)$ trên lưới $H \times W$
      (nơi tâm ảnh là sống mũi AU9, góc trên là chân mày AU1/2/4, góc dưới là khóe miệng AU12/14/15).
    - Đồng thời tách bản đồ đặc trưng theo 3 dải giải phẫu cơ mặt theo chiều dọc (`AdaptiveAvgPool2d((3, 1))`):
      + Dải 1 (Upper Face): Vùng Mắt & Chân mày (quyết định `Fear`, `Surprise`, `Anger`).
      + Dải 2 (Middle Face): Vùng Sống mũi & Gò má (quyết định `Disgust+Contempt`).
      + Dải 3 (Lower Face): Vùng Miệng & Cằm (quyết định `Happiness`, `Sadness`, `Contempt`).
    """

    def __init__(self, in_channels: int, spatial_size: int = 6, region_dim: int = 256):
        super().__init__()
        self.in_channels = in_channels
        self.spatial_size = spatial_size

        # 1. Global Depthwise Convolution (GDConv) chuẩn MobileFaceNet (Chen et al., 2018)
        self.gdconv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=spatial_size,
                stride=1,
                padding=0,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
        )
        # Khởi tạo trọng số GDConv đồng nhất (1 / H*W) để ban đầu tương đương GAP, sau đó học trọng số tọa độ mặt
        with torch.no_grad():
            self.gdconv[0].weight.fill_(1.0 / float(spatial_size * spatial_size))

        # 2. Anatomical 3-Strip Region Pooling (Upper: Eyes/Brows | Mid: Nose/Cheeks | Lower: Mouth/Jaw)
        self.region_proj = nn.Sequential(
            nn.Linear(in_channels * 3, region_dim, bias=False),
            nn.BatchNorm1d(region_dim),
            nn.GELU(),
        )
        self.out_dim = in_channels * 2 + region_dim  # GDConv + GMP + 3-Region Strip

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.size(-1) != self.spatial_size or feat.size(-2) != self.spatial_size:
            feat_aligned = F.interpolate(
                feat, size=(self.spatial_size, self.spatial_size), mode="bilinear", align_corners=False
            )
        else:
            feat_aligned = feat

        # Đặc trưng GDConv bảo toàn vị trí không gian khuôn mặt (MobileFaceNet)
        gd_vec = self.gdconv(feat_aligned).flatten(1)  # (B, C)

        # Đặc trưng cực đại toàn cục GMP (dùng torch.amax tương thích 100% ONNX thay cho adaptive_max_pool2d)
        gmp_vec = torch.amax(feat, dim=(-2, -1))  # (B, C)

        # Đặc trưng 3 vùng giải phẫu (Mắt-Mày / Mũi-Má / Miệng-Cằm) chia tĩnh theo 3 dải chiều cao
        s = self.spatial_size // 3
        strip_upper = feat_aligned[:, :, 0:s, :].mean(dim=(-2, -1))
        strip_mid = feat_aligned[:, :, s : 2 * s, :].mean(dim=(-2, -1))
        strip_lower = feat_aligned[:, :, 2 * s :, :].mean(dim=(-2, -1))
        strips_3 = torch.stack([strip_upper, strip_mid, strip_lower], dim=2).flatten(1)  # (B, 3*C)
        region_vec = self.region_proj(strips_3)  # (B, region_dim)

        return torch.cat([gd_vec, gmp_vec, region_vec], dim=1)


class ResSEBlock(nn.Module):
    """
    Khối Residual tích hợp Chú ý Kênh lai ghép (0.85 ECA + 0.15 SE) và Chú ý Không gian.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        downsample: bool = True,
        use_spatial_att: bool = True,
        dropout_p: float = 0.0,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(negative_slope=0.1, inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.eca = ECABlock(out_channels)
        self.se = SEBlock(out_channels, reduction=16)
        self.use_spatial_att = use_spatial_att
        self.spatial_att = SpatialMicroAttention(kernel_size=3) if use_spatial_att else nn.Identity()

        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2) if downsample else nn.Identity()
        self.dropout = nn.Dropout2d(p=dropout_p) if dropout_p > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)

        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        w_eca = self.eca(out)
        w_se = self.se(out)
        out = out * (0.85 * w_eca + 0.15 * w_se)

        out = self.spatial_att(out)

        out = self.act(out + identity)
        out = self.pool(out)
        out = self.dropout(out)
        return out


class CustomCNN(nn.Module):
    """
    Mạng CustomCNN 4 khối ResSEBlock (64 -> 128 -> 256 -> 512) nâng cấp với `FacialRegionPriorHead`
    (Global Depthwise Conv chuẩn MobileFaceNet + 3-Strip Anatomical Region Pooling).
    """

    def __init__(self, num_classes: int = 7, dropout_rate: float = 0.25):
        super().__init__()
        self.num_classes = num_classes
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
        )
        self.block1 = ResSEBlock(64, 64, downsample=True, use_spatial_att=False, dropout_p=0.05)
        self.block2 = ResSEBlock(64, 128, downsample=True, use_spatial_att=True, dropout_p=0.10)
        self.block3 = ResSEBlock(128, 256, downsample=True, use_spatial_att=True, dropout_p=0.15)
        self.block4 = ResSEBlock(256, 512, downsample=False, use_spatial_att=True, dropout_p=0.20)

        # Đầu gộp đặc trưng theo vùng giải phẫu khuôn mặt + GDConv (MobileFaceNet)
        self.region_head = FacialRegionPriorHead(in_channels=512, spatial_size=6, region_dim=256)

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(self.region_head.out_dim, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for name, m in self.named_modules():
            if "gdconv" in name:
                continue
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0.1, mode="fan_out", nonlinearity="leaky_relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, a=0.1, mode="fan_out", nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.block4.conv2

    def freeze_for_stage2(self) -> None:
        for name, param in self.named_parameters():
            if name.startswith("block4") or name.startswith("region_head") or name.startswith("classifier"):
                param.requires_grad = True
            else:
                param.requires_grad = False

    def unfreeze_all(self) -> None:
        for param in self.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        feat = self.block4(x)  # (B, 512, 6, 6)

        pooled = self.region_head(feat)  # (B, 1280)
        logits = self.classifier(pooled)
        return logits


class CoordinateAttention(nn.Module):
    """
    Residual Coordinate Attention (Hou et al., CVPR 2021 - https://arxiv.org/abs/2103.02907)
    với cổng Residual Zero-Init (`gamma = 0.0`) bảo toàn 100% trọng số Pre-trained ở đầu quá trình học.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid_c = max(16, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mid_c, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_c)
        self.act = nn.Hardswish(inplace=True)

        self.conv_h = nn.Conv2d(mid_c, channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.conv_w = nn.Conv2d(mid_c, channels, kernel_size=1, stride=1, padding=0, bias=True)

        nn.init.constant_(self.conv_h.bias, 1.0)
        nn.init.constant_(self.conv_w.bias, 1.0)
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        b, c, h, w = x.size()

        x_h = torch.mean(x, dim=3, keepdim=True)
        x_w = torch.mean(x, dim=2, keepdim=True).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = torch.sigmoid(self.conv_h(x_h))
        a_w = torch.sigmoid(self.conv_w(x_w))

        att_map = a_h * a_w
        return identity * (1.0 + self.gamma * (att_map - 0.5))


class CoordConvNeXt(nn.Module):
    """
    Kiến trúc Pre-trained `Coord-ConvNeXt` tích hợp:
    1. Backbone `convnext_tiny.fb_in22k_ft_in1k` (hoặc `convnext_small.fb_in22k_ft_in1k`).
    2. `Residual Coordinate Attention` sau mỗi Stage.
    3. `FacialRegionPriorHead` (Global Depthwise Conv chuẩn MobileFaceNet + 3-Strip Anatomical Region Pooling)
       ở Stage 4 kết hợp với đặc trưng độ phân giải cao của Stage 3 (`Multi-Scale + Region-Prior Fusion`),
       giúp phá vỡ ngưỡng bão hòa 86-87% trên FER+.
    """

    def __init__(
        self,
        num_classes: int = 7,
        backbone_name: str = "convnext_tiny.fb_in22k_ft_in1k",
        pretrained: bool = True,
        drop_path_rate: float = 0.15,
        dropout_rate: float = 0.22,
    ):
        super().__init__()
        if timm is None:
            raise ImportError("Cần cài đặt thư viện `timm` để khởi tạo CoordConvNeXt.")

        self.num_classes = num_classes
        self.backbone_name = backbone_name
        try:
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                in_chans=1,
                num_classes=0,
                drop_path_rate=drop_path_rate,
            )
        except Exception:
            fallback_name = backbone_name.split(".")[0]
            self.backbone_name = fallback_name
            self.backbone = timm.create_model(
                fallback_name,
                pretrained=pretrained,
                in_chans=1,
                num_classes=0,
                drop_path_rate=drop_path_rate,
            )

        old_stem_conv: nn.Conv2d = self.backbone.stem[0]
        new_stem_conv = nn.Conv2d(
            in_channels=1,
            out_channels=old_stem_conv.out_channels,
            kernel_size=old_stem_conv.kernel_size,
            stride=(2, 2),
            padding=1,
            bias=old_stem_conv.bias is not None,
        )
        with torch.no_grad():
            new_stem_conv.weight.copy_(old_stem_conv.weight)
            if old_stem_conv.bias is not None and new_stem_conv.bias is not None:
                new_stem_conv.bias.copy_(old_stem_conv.bias)
        self.backbone.stem[0] = new_stem_conv

        stage_dims = []
        for stage in self.backbone.stages:
            if hasattr(stage, "blocks") and len(stage.blocks) > 0:
                blk = stage.blocks[0]
                if hasattr(blk, "conv_dw"):
                    stage_dims.append(blk.conv_dw.in_channels)
                else:
                    stage_dims.append(96)
            else:
                stage_dims.append(96)

        self.stage_dims = stage_dims
        self.coord_attentions = nn.ModuleList([
            CoordinateAttention(channels=c, reduction=16) for c in stage_dims
        ])

        dim_s3 = stage_dims[-2]  # 384
        dim_s4 = stage_dims[-1]  # 768

        self.spatial_drop_s3 = nn.Dropout2d(p=0.10)
        self.spatial_drop_s4 = nn.Dropout2d(p=0.15)

        # Đầu gộp GDConv (MobileFaceNet) + 3-Strip Facial Region cho Stage 4
        self.region_head_s4 = FacialRegionPriorHead(in_channels=dim_s4, spatial_size=6, region_dim=256)
        self.norm_s4 = nn.LayerNorm(self.region_head_s4.out_dim, eps=1e-6)
        self.norm_s3 = nn.LayerNorm(dim_s3, eps=1e-6)

        fused_dim = self.region_head_s4.out_dim + dim_s3

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(fused_dim, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, num_classes),
        )
        self._init_head()

    def _init_head(self) -> None:
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def get_gradcam_target_layer(self) -> nn.Module:
        return self.coord_attentions[-1]

    def freeze_for_stage2(self) -> None:
        for param in self.backbone.stem.parameters():
            param.requires_grad = False
        for idx, stage in enumerate(self.backbone.stages):
            req = idx >= (len(self.backbone.stages) - 2)
            for param in stage.parameters():
                param.requires_grad = req
        for idx, ca in enumerate(self.coord_attentions):
            req = idx >= (len(self.coord_attentions) - 2)
            for param in ca.parameters():
                param.requires_grad = req
        for param in self.region_head_s4.parameters():
            param.requires_grad = True
        for param in self.norm_s4.parameters():
            param.requires_grad = True
        for param in self.norm_s3.parameters():
            param.requires_grad = True
        for param in self.classifier.parameters():
            param.requires_grad = True

    def unfreeze_all(self) -> None:
        for param in self.parameters():
            param.requires_grad = True

    def get_param_groups(
        self,
        lr_backbone: float = 1.8e-4,
        lr_head: float = 6.5e-4,
        weight_decay: float = 0.015,
        layer_decay: float = 0.80,
    ) -> List[Dict[str, Any]]:
        param_groups = []
        no_decay_keywords = {"bias", "norm", "gamma", "bn", "gdconv"}

        def add_group(named_params, lr_val):
            decay_p, no_decay_p = [], []
            for n, p in named_params:
                if not p.requires_grad:
                    continue
                if p.ndim <= 1 or any(k in n.lower() for k in no_decay_keywords):
                    no_decay_p.append(p)
                else:
                    decay_p.append(p)
            if decay_p:
                param_groups.append({"params": decay_p, "lr": lr_val, "weight_decay": weight_decay})
            if no_decay_p:
                param_groups.append({"params": no_decay_p, "lr": lr_val, "weight_decay": 0.0})

        num_stages = len(self.backbone.stages)
        add_group(self.backbone.stem.named_parameters(), lr_backbone * (layer_decay ** num_stages))
        for s_idx, stage in enumerate(self.backbone.stages):
            scale = layer_decay ** (num_stages - 1 - s_idx)
            add_group(stage.named_parameters(), lr_backbone * scale)

        head_named = (
            list(self.coord_attentions.named_parameters())
            + list(self.region_head_s4.named_parameters())
            + list(self.norm_s4.named_parameters())
            + list(self.norm_s3.named_parameters())
            + list(self.classifier.named_parameters())
        )
        add_group(head_named, lr_head)
        return param_groups

    def forward_features_multiscale(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.backbone.stem(x)
        feat_s3 = x
        for idx, (stage, ca) in enumerate(zip(self.backbone.stages, self.coord_attentions)):
            x = stage(x)
            x = ca(x)
            if idx == len(self.backbone.stages) - 2:
                feat_s3 = x
        feat_s4 = x
        return feat_s3, feat_s4

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_s3, feat_s4 = self.forward_features_multiscale(x)
        feat_s3 = self.spatial_drop_s3(feat_s3)
        feat_s4 = self.spatial_drop_s4(feat_s4)

        s4_vec = self.norm_s4(self.region_head_s4(feat_s4))
        gap_s3 = self.norm_s3( torch.mean(feat_s3, dim=(-2, -1)) )

        fused = torch.cat([s4_vec, gap_s3], dim=1)
        logits = self.classifier(fused)
        return logits


class ModelEMA:
    """
    Exponential Moving Average (EMA) của trọng số mô hình với Dynamic Warmup Decay.
    """

    def __init__(self, model: nn.Module, decay: float = 0.997):
        self.ema = copy.deepcopy(model).eval()
        self.decay = float(decay)
        self.num_updates = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        msd = model.state_dict()
        for k, ema_v in self.ema.state_dict().items():
            model_v = msd[k].detach()
            if ema_v.dtype.is_floating_point:
                ema_v.mul_(d).add_(model_v, alpha=1.0 - d)
            else:
                ema_v.copy_(model_v)
