"""CPU inference for checkpoints exported by the IAM training notebooks."""

from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import torch
from PIL import Image
from skimage.transform import resize
from torch import nn
from torch.nn import functional as F

ALPHABET = "_!#&" + chr(92) + "()*+,-.'" + chr(34) + "/0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz "
IMAGE_SIZE = (124, 1751)
SEN_ARCHITECTURE = "iam_hetr_4conv_16_32_64_128_v2"
StyleBiases = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
PaddingColor = Literal["black", "white"]


class PreparedInput(NamedTuple):
    pixels: np.ndarray
    padding_tblr: tuple[int, int, int, int]

class SELayer(nn.Module):

    def __init__(self, c):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(c, c // 16, bias=False), nn.ReLU(), nn.Linear(c // 16, c, bias=False), nn.Sigmoid())

    def forward(self, x):
        b, c, _, _ = x.shape
        return x * self.fc(self.pool(x).view(b, c)).view(b, c, 1, 1)

def simam(x):
    n = x.shape[2] * x.shape[3] - 1
    d = (x - x.mean((2, 3), keepdim=True)).pow(2)
    v = d.sum((2, 3), keepdim=True) / n
    return x * torch.sigmoid(d / (4 * (v + 0.001)) + 0.5)

class OCRModel(nn.Module):

    def __init__(
        self, classes: int = 81, use_ham: bool = True, use_visual_context: bool = True,
        *, context_first: bool = False,
    ) -> None:
        super().__init__()
        self.use_ham = use_ham
        self.use_visual_context = use_visual_context
        self.context_first = context_first
        self.b0_c1 = nn.Conv2d(1, 32, 3, 1, 1)
        self.b0_b1 = nn.BatchNorm2d(32)
        self.b0_p = nn.MaxPool2d(3, 2)
        self.b1_c1 = nn.Conv2d(32, 32, 3, 1, 1)
        self.b1_b1 = nn.BatchNorm2d(32)
        self.b1_c2 = nn.Conv2d(32, 32, 3, 1, 1)
        self.b1_b2 = nn.BatchNorm2d(32)
        self.b1_p = nn.MaxPool2d(2, 2)
        self.b2_c1 = nn.Conv2d(32, 64, 3, 1, 1)
        self.b2_b1 = nn.BatchNorm2d(64)
        self.b2_c2 = nn.Conv2d(64, 64, 3, 1, 1)
        self.b2_b2 = nn.BatchNorm2d(64)
        self.b2_up1c = nn.Conv2d(32, 64, 1, 1)
        self.b2_up1b = nn.BatchNorm2d(64)
        self.b2_p = nn.MaxPool2d(2, 2)
        self.b3_c1 = nn.Conv2d(64, 128, 3, 1, 1)
        self.b3_b1 = nn.BatchNorm2d(128)
        self.b3_c2 = nn.Conv2d(128, 128, 3, 1, 1)
        self.b3_b2 = nn.BatchNorm2d(128)
        self.b3_c3 = nn.Conv2d(128, 128, 3, 1, 1)
        self.b3_b3 = nn.BatchNorm2d(128)
        self.b3_c4 = nn.Conv2d(128, 128, 3, 1, 1)
        self.b3_b4 = nn.BatchNorm2d(128)
        self.b3_up1c = nn.Conv2d(64, 128, 1, 1)
        self.b3_up1b = nn.BatchNorm2d(128)
        self.b3_p = nn.MaxPool2d((2, 1), (2, 1))
        self.b4_c1 = nn.Conv2d(128, 256, 3, 1, 1)
        self.b4_b1 = nn.BatchNorm2d(256)
        self.b4_c2 = nn.Conv2d(256, 256, 3, 1, 1)
        self.b4_b2 = nn.BatchNorm2d(256)
        self.b4_c3 = nn.Conv2d(256, 512, (3, 1), 1, 1)
        self.b4_b3 = nn.BatchNorm2d(512)
        self.b4_c4 = nn.Conv2d(512, 512, (2, 1), 1, 1)
        self.b4_b4 = nn.BatchNorm2d(512)
        self.b4_up1c = nn.Conv2d(128, 256, 1, 1)
        self.b4_up1b = nn.BatchNorm2d(256)
        self.b4_up2c = nn.Conv2d(256, 512, (2, 1), 1, (1, 2))
        self.b4_up2b = nn.BatchNorm2d(512)
        if use_ham:
            self.b0_se = SELayer(32)
            self.b1_se = SELayer(32)
            self.b2_se = SELayer(64)
            self.b3_se = SELayer(128)
            self.b4_se = SELayer(512)
        self.map2seq = nn.Linear(512, 64)
        self.rnn1 = nn.LSTM(64, 256, bidirectional=True)
        self.rnn2 = nn.LSTM(512, 256, bidirectional=True)
        self.dense = nn.Linear(1024 if use_visual_context else 512, classes)

    def att(self, x):
        return simam(x) if self.use_ham else x

    def forward(self, x: torch.Tensor, style_biases: StyleBiases | None = None) -> torch.Tensor:
        o = self.b0_c1(x)
        if style_biases is not None:
            o = o + style_biases[0]
        o = self.att(F.relu(self.b0_b1(o)))
        if self.use_ham:
            o = self.b0_se(o)
        o = self.b0_p(o)
        ident = o
        r = self.b1_c1(o)
        if style_biases is not None:
            r = r + style_biases[1]
        r = self.att(F.relu(self.b1_b1(r)))
        r = self.b1_c2(r)
        if style_biases is not None:
            r = r + style_biases[2]
        r = self.b1_b2(r)
        o = self.att(F.relu(ident + r))
        if self.use_ham:
            o = self.b1_se(o)
        o = self.b1_p(o)
        ident = self.b2_up1b(self.b2_up1c(o))
        r = self.att(F.relu(self.b2_b1(self.b2_c1(o))))
        r = self.b2_b2(self.b2_c2(r))
        o = self.att(F.relu(ident + r))
        if self.use_ham:
            o = self.b2_se(o)
        o = self.b2_p(o)
        ident = self.b3_up1b(self.b3_up1c(o))
        r = self.att(F.relu(self.b3_b1(self.b3_c1(o))))
        r = self.b3_b2(self.b3_c2(r))
        o = self.att(F.relu(ident + r))
        ident = o
        r = self.att(F.relu(self.b3_b3(self.b3_c3(o))))
        r = self.b3_b4(self.b3_c4(r))
        o = self.att(F.relu(ident + r))
        if self.use_ham:
            o = self.b3_se(o)
        o = self.b3_p(o)
        ident = self.b4_up1b(self.b4_up1c(o))
        r = self.att(F.relu(self.b4_b1(self.b4_c1(o))))
        r = self.b4_b2(self.b4_c2(r))
        o = self.att(F.relu(ident + r))
        ident = self.b4_up2b(self.b4_up2c(o))
        r = self.att(F.relu(self.b4_b3(self.b4_c3(o))))
        r = self.b4_b4(self.b4_c4(r))
        o = self.att(F.relu(ident + r))
        if self.use_ham:
            o = self.b4_se(o)
        b, c, _, w = o.shape
        vis = F.adaptive_avg_pool2d(o, (1, w)).view(b, c, w).permute(2, 0, 1)
        ctx, _ = self.rnn1(self.map2seq(vis))
        ctx, _ = self.rnn2(ctx)
        if not self.use_visual_context:
            return self.dense(ctx)
        features = (ctx, vis) if self.context_first else (vis, ctx)
        return self.dense(torch.cat(features, dim=2))


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)))


class StyleEncoder(nn.Module):
    """Extract the global style vector from the notebook's writer classifier."""

    def __init__(self, writer_count: int) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            ConvBlock(1, 16), nn.MaxPool2d(3, 2),
            ConvBlock(16, 32), nn.MaxPool2d(2, 2),
            ConvBlock(32, 64), nn.MaxPool2d(2, 2),
            ConvBlock(64, 128), nn.MaxPool2d((2, 1)),
        )
        self.map2seq = nn.Linear(128, 32)
        self.rnn1 = nn.LSTM(32, 128, bidirectional=True)
        # The classifier is part of the saved state. FWA uses the vector before it.
        self.dense = nn.Linear(256, writer_count)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.cnn(image)
        sequence = F.adaptive_avg_pool2d(features, (1, features.shape[3])).squeeze(2)
        sequence = sequence.permute(2, 0, 1)
        context, _ = self.rnn1(self.map2seq(sequence))
        pooled = F.adaptive_avg_pool2d(context.transpose(0, 1), (1, context.shape[2]))
        return pooled.squeeze(1)


class Bridge(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.global_dense1 = nn.Linear(256, 256)
        self.global_dense2 = nn.Linear(256, 128)
        self.ada_trans0 = nn.Linear(128, 32)
        self.ada_trans11 = nn.Linear(128, 32)
        self.ada_trans12 = nn.Linear(128, 32)

    def forward(self, style: torch.Tensor) -> StyleBiases:
        features = F.relu(self.global_dense2(F.relu(self.global_dense1(style))))
        return (
            self.ada_trans0(features)[:, :, None, None],
            self.ada_trans11(features)[:, :, None, None],
            self.ada_trans12(features)[:, :, None, None],
        )


class M4StyleEncoder(nn.Module):
    """Return the sequence used by the HETR M4 style bridge."""

    def __init__(self) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(3, 2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d((2, 1)),
        )
        self.map2seq = nn.Linear(128, 32)
        self.rnn = nn.LSTM(32, 128, bidirectional=True)
        self.classifier = nn.Linear(256, 283)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.cnn(image)
        sequence = F.adaptive_avg_pool2d(features, (1, features.shape[-1])).squeeze(2)
        sequence = sequence.permute(2, 0, 1)
        context, _ = self.rnn(self.map2seq(sequence))
        return context.transpose(0, 1)


class M4Bridge(nn.Module):
    def __init__(self, tau: int | None) -> None:
        super().__init__()
        self.tau = tau
        self.global_transform = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU())
        self.local_transform = (
            nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU())
            if tau is not None else None
        )
        inputs = 128 if tau is None else 256
        self.adaptation = nn.ModuleList([nn.Linear(inputs, 32) for _ in range(3)])

    def forward(self, sequence: torch.Tensor, widths: tuple[int, int, int]) -> StyleBiases:
        global_style = self.global_transform(sequence.mean(dim=1))
        if self.tau is None or self.local_transform is None:
            first, second, third = [layer(global_style)[:, :, None, None] for layer in self.adaptation]
            return first, second, third

        steps = sequence.shape[1]
        positions = torch.arange(steps, device=sequence.device)
        left = (positions - self.tau).clamp(min=0)
        right = (positions + self.tau).clamp(max=steps - 1)
        local_style = self.local_transform(torch.cat((sequence[:, left], sequence, sequence[:, right]), dim=2))
        joint_style = torch.cat((global_style.unsqueeze(1).expand(-1, steps, -1), local_style), dim=2)
        first, second, third = [
            F.interpolate(layer(joint_style).transpose(1, 2), size=width, mode="linear", align_corners=False).unsqueeze(2)
            for layer, width in zip(self.adaptation, widths, strict=True)
        ]
        return first, second, third


class M4Model(nn.Module):
    """Joint FWA exported by notebook/HETR/train-fwa.ipynb on the training branch."""

    def __init__(self, tau: int | None) -> None:
        super().__init__()
        self.recognizer = OCRModel(len(ALPHABET))
        self.sen = M4StyleEncoder()
        self.bridge = M4Bridge(tau)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        width = image.shape[-1]
        pooled_width = (width - 3) // 2 + 1
        biases = self.bridge(self.sen(image), (width, pooled_width, pooled_width))
        return self.recognizer(image, biases)


def preprocess(image: Image.Image, *, senocr: bool = False) -> np.ndarray:
    """Apply the validation transform used by the checkpoint's notebook."""
    return preprocess_for_inference(image, senocr=senocr)


def preprocess_for_inference(
    image: Image.Image, *, senocr: bool = False, padding_color: PaddingColor = "white",
    upscale: bool = False, contrast: int = 100,
) -> np.ndarray:
    """Prepare a grayscale line image using the benchmark resize and padding."""
    return preprocess_for_inference_with_metadata(
        image, senocr=senocr, padding_color=padding_color, upscale=upscale, contrast=contrast,
    ).pixels


def preprocess_for_inference_with_metadata(
    image: Image.Image, *, senocr: bool = False, padding_color: PaddingColor = "white",
    upscale: bool = False, contrast: int = 100,
) -> PreparedInput:
    """Fit the grayscale image and return centered padding as T/B/L/R."""
    pixels = 1.0 - np.asarray(image, dtype=np.float32) / 255.0
    height, width = IMAGE_SIZE
    source_height, source_width = pixels.shape
    if upscale or source_height > height or source_width > width:
        height_scale = height / source_height
        width_scale = width / source_width
        if senocr:
            if height_scale * source_width <= width:
                target = (height, max(1, int(height_scale * source_width)))
            else:
                target = (max(1, int(width_scale * source_height)), width)
            pixels = resize(pixels, target).astype(np.float32)
        else:
            scale = min(height_scale, width_scale)
            resize_dimension = round if scale > 1 else int
            target = (
                max(1, min(height, resize_dimension(scale * source_height))),
                max(1, min(width, resize_dimension(scale * source_width))),
            )
            pixels = resize(
                pixels, target, order=1, preserve_range=True, anti_aliasing=True,
            ).astype(np.float32)

    if contrast != 100:
        pixels = np.clip((pixels - 0.5) * (contrast / 100) + 0.5, 0, 1)

    pad_height, pad_width = height - pixels.shape[0], width - pixels.shape[1]
    top, left = pad_height // 2, pad_width // 2
    padding_tblr = (top, pad_height - top, left, pad_width - left)
    pixels = np.pad(
        pixels, ((padding_tblr[0], padding_tblr[1]), (padding_tblr[2], padding_tblr[3])),
        mode="constant", constant_values=0.0 if padding_color == "black" else 1.0,
    )
    return PreparedInput(np.clip(pixels, 0, 1).astype(np.float32), padding_tblr)


class NotebookOCR:
    def __init__(self, checkpoint: Path) -> None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.senocr = "metadata" in payload and "models" in payload
        self.model: nn.Module
        self.style_encoder: StyleEncoder | None = None
        self.bridge: Bridge | None = None
        if self.senocr:
            self._load_senocr(payload)
        elif payload["contract"].get("stage") == "fwa":
            self._load_m4(payload)
        else:
            self._load_ocr(payload)

    def _load_ocr(self, payload: dict) -> None:
        contract = payload["contract"]
        if (
            contract.get("task") != "ocr"
            or contract.get("alphabet") != ALPHABET
            or tuple(contract.get("image_size", ())) != IMAGE_SIZE
            or type(contract.get("use_ham")) is not bool
            or type(contract.get("use_visual_context")) is not bool
        ):
            raise ValueError("Checkpoint must match the train-ocr.ipynb OCR contract")

        self.model = OCRModel(len(ALPHABET), contract["use_ham"], contract["use_visual_context"])
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.eval()

    def _load_m4(self, payload: dict) -> None:
        contract = payload["contract"]
        variant = contract.get("style_variant")
        tau = contract.get("style", {}).get("tau")
        if (
            payload.get("mode") != "train"
            or contract.get("variant") != "M3+SEN"
            or contract.get("alphabet") != ALPHABET
            or tuple(contract.get("image_size", ())) != IMAGE_SIZE
            or (variant, tau) not in (("global", None), ("connection2_tau3", 3))
        ):
            raise ValueError("Checkpoint must match the HETR M4 Global or Local inference contract")

        self.model = M4Model(tau)
        self.model.load_state_dict(payload["model"], strict=True)
        self.model.eval()

    def _load_senocr(self, payload: dict) -> None:
        metadata = payload["metadata"]
        stage = metadata.get("stage")
        if (
            stage not in ("ocr", "fwa")
            or metadata.get("mode") != "train"
            or metadata.get("alphabet") != ALPHABET
            or tuple(metadata.get("image_size", ())) != IMAGE_SIZE
        ):
            raise ValueError("Checkpoint must match the train-senocr.ipynb OCR or FWA inference contract")

        states = payload["models"]
        self.model = OCRModel(len(ALPHABET), context_first=True)
        self.model.load_state_dict(states["recognizer"], strict=True)
        self.model.eval()

        if stage == "fwa":
            writers = metadata.get("writer_to_idx")
            if metadata.get("sen_architecture") != SEN_ARCHITECTURE or not isinstance(writers, dict) or not writers:
                raise ValueError("Checkpoint must specify the IAM SEN architecture and writer mapping")
            self.style_encoder = StyleEncoder(len(writers))
            self.style_encoder.load_state_dict(states["sen"], strict=True)
            self.style_encoder.eval()
            self.bridge = Bridge()
            self.bridge.load_state_dict(states["bridge"], strict=True)
            self.bridge.eval()

    def predict_logits(self, tensor: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            if self.style_encoder is not None and self.bridge is not None:
                return self.model(tensor, self.bridge(self.style_encoder(tensor)))
            return self.model(tensor)

    def prepare_input_with_metadata(
        self, image: Image.Image, *, padding_color: PaddingColor = "white",
        upscale: bool = False, contrast: int = 100,
    ) -> PreparedInput:
        """Return the exact model array and its padding metadata."""
        return preprocess_for_inference_with_metadata(
            image, senocr=self.senocr, padding_color=padding_color, upscale=upscale, contrast=contrast,
        )

    def prepare_input(self, image: Image.Image, *, padding_color: PaddingColor = "white") -> np.ndarray:
        """Return the exact normalized image array used by model inference."""
        return self.prepare_input_with_metadata(image, padding_color=padding_color).pixels

    def transcribe_prepared(self, pixels: np.ndarray) -> str:
        """Decode a transcript from an already-preprocessed model input."""
        tensor = torch.from_numpy(pixels)[None, None]
        path = self.predict_logits(tensor).argmax(dim=2)[:, 0].tolist()

        letters = []
        previous = None
        for index in path:
            if index != previous and index != 0:
                letters.append(ALPHABET[index])
            previous = index
        return "".join(letters)

    def __call__(
        self, image: Image.Image, *, padding_color: PaddingColor = "white",
        upscale: bool = False, contrast: int = 100,
    ) -> str:
        prepared = self.prepare_input_with_metadata(
            image, padding_color=padding_color, upscale=upscale, contrast=contrast,
        )
        return self.transcribe_prepared(prepared.pixels)
