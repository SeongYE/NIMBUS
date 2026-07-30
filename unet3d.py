import torch
import torch.nn as nn
import torch.nn.functional as F


MODALITY_INPUT_CHANNELS = {"r": 1, "s": 2, "n": 8}


VARIANT_CONFIGS = {"baseline": ["basic", "basic", "basic", "basic"], 
                   "dilated": ["basic", "basic", "basic", "dilated"], 
                   "largekernel": ["basic", "basic", "basic", "largekernel"], 
                   "maxvit": ["basic", "basic", "basic", "maxvit"]}

FUSION_TYPES = {"concat", "add", "me"}


def normalize_modality(modality: str) -> str:
    key = modality.strip().lower()
    if not key:
        raise ValueError("Modality cannot be empty.")
    if set(key) - set("rsn"):
        raise ValueError(f"Unsupported modality: {modality}")
    if "r" not in key:
        raise ValueError("Modality must include 'r' (radar).")
    normalized = "".join(ch for ch in "rsn" if ch in key)
    if normalized == "r":
        return normalized
    if normalized not in {"rn", "rs", "rsn"}:
        raise ValueError(f"Unsupported modality combination: {modality}")
    return normalized


def resolve_variant(variant: str | None) -> str:
    if variant is None:
        return "baseline"
    key = variant.strip().lower()
    if not key:
        return "baseline"
    if key not in VARIANT_CONFIGS: raise ValueError(f"Unsupported variant: {variant}. Available: {sorted(VARIANT_CONFIGS)}")
    return key


def resolve_fusion(fusion: str | None) -> str:
    if fusion is None:
        return "concat"
    key = fusion.strip().lower()
    if not key:
        return "concat"
    if key not in FUSION_TYPES: raise ValueError(f"Unsupported fusion: {fusion}. Available: {sorted(FUSION_TYPES)}")
    return key


def get_input_channels(modality: str) -> int:
    modality = normalize_modality(modality)
    return sum(MODALITY_INPUT_CHANNELS[m] for m in modality)


def build_inputs(x_radar, x_sat, x_nwp, modality: str, as_dict: bool = False):
    modality = normalize_modality(modality)
    tensors = {"r": x_radar}
    if "s" in modality: tensors["s"] = x_sat
    if "n" in modality: tensors["n"] = x_nwp
    if as_dict: return tensors
    return torch.cat([tensors[m] for m in "rsn" if m in tensors], dim=2)


def conv3d_block(in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1):
    return nn.Sequential(nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation), nn.BatchNorm3d(out_channels), nn.ReLU(inplace=True))


class LargeKernelConv3DBlock(nn.Module):
    def __init__(self, channels, kernel_size=(3, 11, 11)):
        super().__init__()
        padding = tuple((k - 1) // 2 for k in kernel_size)
        self.block = conv3d_block(channels, channels, kernel_size=kernel_size, padding=padding)

    def forward(self, x):
        return self.block(x)


class MaxViTBlock3D(nn.Module):
    def __init__(self, channels, num_heads=4, window_size=8):
        super().__init__()
        self.window_size = window_size
        self.local_conv = nn.Conv3d(
            channels,
            channels,
            kernel_size=3,
            padding=1,
            groups=channels,
            bias=False,
        )
        self.local_norm = nn.BatchNorm3d(channels)
        self.local_act = nn.ReLU(inplace=True)
        self.norm1 = nn.LayerNorm(channels)
        self.window_attn = nn.MultiheadAttention(channels, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(channels)
        self.grid_attn = nn.MultiheadAttention(channels, num_heads=num_heads, batch_first=True)
        self.ffn_norm = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 4),
            nn.GELU(),
            nn.Linear(channels * 4, channels),
        )

    def _window_partition(self, x):
        b, h, w, c = x.shape
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        if pad_h or pad_w:
            x = F.pad(x.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h)).permute(0, 2, 3, 1)
        hp, wp = x.shape[1], x.shape[2]
        windows = x.reshape(b, hp // ws, ws, wp // ws, ws, c)
        windows = windows.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, c)
        return windows, (h, w, hp, wp)

    def _window_reverse(self, windows, meta):
        h, w, hp, wp = meta
        ws = self.window_size
        num_windows = (hp // ws) * (wp // ws)
        b = windows.shape[0] // num_windows
        x = windows.reshape(b, hp // ws, wp // ws, ws, ws, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, hp, wp, -1)
        return x[:, :h, :w, :]

    def _grid_partition(self, x):
        b, h, w, c = x.shape
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        if pad_h or pad_w:
            x = F.pad(x.permute(0, 3, 1, 2), (0, pad_w, 0, pad_h)).permute(0, 2, 3, 1)
        hp, wp = x.shape[1], x.shape[2]
        grids = x.reshape(b, hp // ws, ws, wp // ws, ws, c)
        grids = grids.permute(0, 2, 4, 1, 3, 5).reshape(-1, (hp // ws) * (wp // ws), c)
        return grids, (h, w, hp, wp)

    def _grid_reverse(self, grids, meta):
        h, w, hp, wp = meta
        ws = self.window_size
        groups = ws * ws
        b = grids.shape[0] // groups
        x = grids.reshape(b, ws, ws, hp // ws, wp // ws, -1)
        x = x.permute(0, 3, 1, 4, 2, 5).reshape(b, hp, wp, -1)
        return x[:, :h, :w, :]

    def forward(self, x):
        shortcut = x
        x = self.local_act(self.local_norm(self.local_conv(x)))
        b, c, t, h, w = x.shape
        x = x.permute(0, 2, 3, 4, 1).reshape(b * t, h, w, c)

        windows, meta = self._window_partition(x)
        windows = self.norm1(windows)
        windows_attn, _ = self.window_attn(windows, windows, windows, need_weights=False)
        x = self._window_reverse(windows + windows_attn, meta)

        grids, meta = self._grid_partition(x)
        grids = self.norm2(grids)
        grids_attn, _ = self.grid_attn(grids, grids, grids, need_weights=False)
        x = self._grid_reverse(grids + grids_attn, meta)

        x = x + self.ffn(self.ffn_norm(x))
        x = x.view(b, t, h, w, c).permute(0, 4, 1, 2, 3).contiguous()
        return x + shortcut


def build_stage_op(block_type: str, channels: int):
    if block_type == "basic": return conv3d_block(channels, channels)
    if block_type == "dilated": return conv3d_block(channels, channels, kernel_size=3, padding=5, dilation=5)
    if block_type == "largekernel": return LargeKernelConv3DBlock(channels)
    if block_type == "maxvit": return MaxViTBlock3D(channels)
    raise ValueError(f"Unsupported block type: {block_type}")


class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels, block_type="basic"):
        super().__init__()
        self.conv1 = conv3d_block(in_channels, out_channels)
        self.conv2 = build_stage_op(block_type, out_channels)
        self.pool = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

    def forward(self, x):
        x = self.conv2(self.conv1(x))
        return x, self.pool(x)


class FusionEncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.encode = nn.Sequential(conv3d_block(in_channels, out_channels), conv3d_block(out_channels, out_channels))
        self.pool = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

    def forward(self, x):
        x = self.encode(x)
        return x, self.pool(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.upconv = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.decode = nn.Sequential(conv3d_block(out_channels * 2, out_channels), conv3d_block(out_channels, out_channels))

    def forward(self, x, skip_connection):
        x = self.upconv(x)
        x = torch.cat([x, skip_connection], dim=1)
        return self.decode(x)


class UNet3D(nn.Module):
    def __init__(self, in_channels, out_channels=1, t_in=6, t_out=6, base_channels=64, encoder_blocks=None):
        super().__init__()
        encoder_blocks = encoder_blocks or VARIANT_CONFIGS["baseline"]
        if len(encoder_blocks) != 4:
            raise ValueError("encoder_blocks must contain exactly 4 stage names.")

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 4

        self.enc1 = EncoderBlock(in_channels, c1, encoder_blocks[0])
        self.enc2 = EncoderBlock(c1, c2, encoder_blocks[1])
        self.enc3 = EncoderBlock(c2, c3, encoder_blocks[2])
        self.enc4 = EncoderBlock(c3, c4, encoder_blocks[3])

        self.dec4 = DecoderBlock(c4, c3)
        self.dec3 = DecoderBlock(c3, c2)
        self.dec2 = DecoderBlock(c2, c1)

        self.final = nn.Conv3d(c1, out_channels, kernel_size=1)
        self.time_head = nn.Conv3d(t_in, t_out, kernel_size=1)

    def forward(self, x):
        x = x.permute(0, 2, 1, 3, 4).contiguous()

        enc1, enc1_pool = self.enc1(x)
        enc2, enc2_pool = self.enc2(enc1_pool)
        enc3, enc3_pool = self.enc3(enc2_pool)
        enc4, _ = self.enc4(enc3_pool)

        dec4 = self.dec4(enc4, enc3)
        dec3 = self.dec3(dec4, enc2)
        dec2 = self.dec2(dec3, enc1)

        out = self.final(dec2)
        out = out.permute(0, 2, 1, 3, 4).contiguous()
        return self.time_head(out)


class SharedUNetBody(nn.Module):
    def __init__(self, in_channels, out_channels=1, t_in=6, t_out=6, base_channels=64):
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 4
        self.enc1 = FusionEncoderBlock(in_channels, c1)
        self.enc2 = FusionEncoderBlock(c1, c2)
        self.enc3 = FusionEncoderBlock(c2, c3)
        self.enc4 = FusionEncoderBlock(c3, c4)
        self.dec4 = DecoderBlock(c4, c3)
        self.dec3 = DecoderBlock(c3, c2)
        self.dec2 = DecoderBlock(c2, c1)
        self.final = nn.Conv3d(c1, out_channels, kernel_size=1)
        self.time_head = nn.Conv3d(t_in, t_out, kernel_size=1)

    def forward(self, x):
        enc1, enc1_pool = self.enc1(x)
        enc2, enc2_pool = self.enc2(enc1_pool)
        enc3, enc3_pool = self.enc3(enc2_pool)
        enc4, _ = self.enc4(enc3_pool)
        dec4 = self.dec4(enc4, enc3)
        dec3 = self.dec3(dec4, enc2)
        dec2 = self.dec2(dec3, enc1)
        out = self.final(dec2)
        out = out.permute(0, 2, 1, 3, 4).contiguous()
        return self.time_head(out)


class MultiEncoderFusionUNet3D(nn.Module):
    def __init__(self, modality="rsn", out_channels=1, t_in=6, t_out=6, base_channels=64):
        super().__init__()
        self.active_modalities = [m for m in "rsn" if m in normalize_modality(modality)]

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 4

        self.modal_encoders = nn.ModuleDict()
        for m in self.active_modalities:
            self.modal_encoders[m] = nn.ModuleList([FusionEncoderBlock(MODALITY_INPUT_CHANNELS[m], c1), FusionEncoderBlock(c1, c2), FusionEncoderBlock(c2, c3), FusionEncoderBlock(c3, c4)])

        fused_channels = len(self.active_modalities)
        self.fuse1 = nn.Conv3d(c1 * fused_channels, c1, kernel_size=1)
        self.fuse2 = nn.Conv3d(c2 * fused_channels, c2, kernel_size=1)
        self.fuse3 = nn.Conv3d(c3 * fused_channels, c3, kernel_size=1)
        self.fuse4 = nn.Conv3d(c4 * fused_channels, c4, kernel_size=1)

        self.dec4 = DecoderBlock(c4, c3)
        self.dec3 = DecoderBlock(c3, c2)
        self.dec2 = DecoderBlock(c2, c1)
        self.final = nn.Conv3d(c1, out_channels, kernel_size=1)
        self.time_head = nn.Conv3d(t_in, t_out, kernel_size=1)

    def encode_one_modality(self, x, encoder_stack):
        enc1, pool1 = encoder_stack[0](x)
        enc2, pool2 = encoder_stack[1](pool1)
        enc3, pool3 = encoder_stack[2](pool2)
        enc4, _ = encoder_stack[3](pool3)
        return enc1, enc2, enc3, enc4

    def forward(self, x_dict):
        stage1 = []
        stage2 = []
        stage3 = []
        stage4 = []

        for modality in self.active_modalities:
            enc1, enc2, enc3, enc4 = self.encode_one_modality(
                x_dict[modality],
                self.modal_encoders[modality],
            )
            stage1.append(enc1)
            stage2.append(enc2)
            stage3.append(enc3)
            stage4.append(enc4)

        enc1 = self.fuse1(torch.cat(stage1, dim=1))
        enc2 = self.fuse2(torch.cat(stage2, dim=1))
        enc3 = self.fuse3(torch.cat(stage3, dim=1))
        enc4 = self.fuse4(torch.cat(stage4, dim=1))

        dec4 = self.dec4(enc4, enc3)
        dec3 = self.dec3(dec4, enc2)
        dec2 = self.dec2(dec3, enc1)

        out = self.final(dec2)
        out = out.permute(0, 2, 1, 3, 4).contiguous()
        return self.time_head(out)


class FusionUNet3D(nn.Module):
    def __init__(self, modality="rsn", fusion_type="concat", out_channels=1, t_in=6, t_out=6, base_channels=64):
        super().__init__()
        self.fusion_type = resolve_fusion(fusion_type)
        self.active_modalities = [m for m in "rsn" if m in normalize_modality(modality)]

        if self.fusion_type == "concat":
            total_in_channels = sum(MODALITY_INPUT_CHANNELS[m] for m in self.active_modalities)
            self.body = SharedUNetBody(in_channels=total_in_channels, out_channels=out_channels, t_in=t_in, t_out=t_out, base_channels=base_channels)
        elif self.fusion_type == "add":
            self.projectors = nn.ModuleDict({m: nn.Sequential(nn.Conv3d(MODALITY_INPUT_CHANNELS[m], base_channels, kernel_size=1), nn.BatchNorm3d(base_channels), nn.ReLU(inplace=True)) for m in self.active_modalities})
            self.body = SharedUNetBody(in_channels=base_channels, out_channels=out_channels, t_in=t_in, t_out=t_out, base_channels=base_channels)
        else:
            self.body = MultiEncoderFusionUNet3D(modality=modality, out_channels=out_channels, t_in=t_in, t_out=t_out, base_channels=base_channels)

    def forward(self, inputs):
        if self.fusion_type == "concat":
            if torch.is_tensor(inputs):
                x = inputs
            else:
                x = torch.cat([inputs[m] for m in self.active_modalities], dim=2)
            return self.body(x.permute(0, 2, 1, 3, 4).contiguous())

        if self.fusion_type == "add":
            projected = [self.projectors[m](inputs[m].permute(0, 2, 1, 3, 4).contiguous()) for m in self.active_modalities]
            x = torch.stack(projected, dim=0).sum(dim=0)
            return self.body(x.permute(0, 2, 1, 3, 4).contiguous())

        x_dict = {m: inputs[m].permute(0, 2, 1, 3, 4).contiguous() for m in self.active_modalities}
        return self.body(x_dict)


def build_model(modality="r", variant=None, fusion="concat", out_channels=1, t_in=6, t_out=6, base_channels=64):
    modality = normalize_modality(modality)
    variant = resolve_variant(variant)
    fusion = resolve_fusion(fusion)

    if fusion == "concat" and variant != "baseline":
        return UNet3D(in_channels=get_input_channels(modality), out_channels=out_channels, t_in=t_in, t_out=t_out, base_channels=base_channels, encoder_blocks=VARIANT_CONFIGS[variant])
    if variant != "baseline": raise ValueError(f"fusion='{fusion}' currently supports only baseline variant, but got variant='{variant}'.")

    return FusionUNet3D(modality=modality, fusion_type=fusion, out_channels=out_channels, t_in=t_in, t_out=t_out, base_channels=base_channels)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(modality="rsn", variant="maxvit").to(device)
    x = torch.randn(2, 6, 11, 224, 224, device=device)
    y = model(x)
    print("input:", x.shape, "output:", y.shape)
