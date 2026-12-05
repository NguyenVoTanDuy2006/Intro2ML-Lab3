"""Inference architecture and preprocessing from notebook/train-ocr.ipynb."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from skimage.transform import resize
from torch import nn
from torch.nn import functional as F

ALPHABET = "_!#&" + chr(92) + "()*+,-.'" + chr(34) + "/0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz "
IMAGE_SIZE = (124, 1751)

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

    def __init__(self, classes=81, use_ham=True, use_visual_context=True):
        super().__init__()
        self.use_ham = use_ham
        self.use_visual_context = use_visual_context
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

    def forward(self, x):
        o = self.att(F.relu(self.b0_b1(self.b0_c1(x))))
        if self.use_ham:
            o = self.b0_se(o)
        o = self.b0_p(o)
        ident = o
        r = self.att(F.relu(self.b1_b1(self.b1_c1(o))))
        r = self.b1_b2(self.b1_c2(r))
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
        feats = torch.cat((vis, ctx), 2) if self.use_visual_context else ctx
        return self.dense(feats)


def preprocess(image: Image.Image) -> np.ndarray:
    """Mirror the notebook's validation transform without train augmentation."""
    pixels = 1.0 - np.asarray(image, dtype=np.float32) / 255.0
    height, width = IMAGE_SIZE
    scale = min(height / pixels.shape[0], width / pixels.shape[1], 1.0)
    if scale < 1:
        resized_height = max(1, min(height, int(scale * pixels.shape[0])))
        resized_width = max(1, min(width, int(scale * pixels.shape[1])))
        pixels = resize(
            pixels, (resized_height, resized_width),
            order=1, preserve_range=True, anti_aliasing=True,
        ).astype(np.float32)

    pad_height, pad_width = height - pixels.shape[0], width - pixels.shape[1]
    top, left = pad_height // 2, pad_width // 2
    pixels = np.pad(
        pixels, ((top, pad_height - top), (left, pad_width - left)),
        mode="constant", constant_values=1.0,
    )
    return np.clip(pixels, 0, 1).astype(np.float32)


class NotebookOCR:
    def __init__(self, checkpoint: Path) -> None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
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

    def __call__(self, image: Image.Image) -> str:
        tensor = torch.from_numpy(preprocess(image))[None, None]
        with torch.inference_mode():
            path = self.model(tensor).argmax(dim=2)[:, 0].tolist()

        letters = []
        previous = None
        for index in path:
            if index != previous and index != 0:
                letters.append(ALPHABET[index])
            previous = index
        return "".join(letters)
