"""Paired augmentation. Albumentations applies geometry to image and mask together, always with
nearest-neighbour interpolation for the mask, and photometric changes to the image only."""

from __future__ import annotations

import albumentations as A
import cv2

from roadvision.config import AugmentConfig


def train_transform(height: int, width: int, cfg: AugmentConfig) -> A.Compose:
    ratio = width / height
    return A.Compose(
        [
            A.RandomResizedCrop(
                size=(height, width),
                scale=(cfg.crop_scale_min, 1.0),
                ratio=(ratio * 0.9, ratio * 1.1),
                interpolation=cv2.INTER_AREA,
                mask_interpolation=cv2.INTER_NEAREST,
            ),
            # Safe here: none of the five classes encodes left/right.
            A.HorizontalFlip(p=cfg.hflip),
            A.OneOf(
                [
                    A.RandomBrightnessContrast(0.25, 0.25),
                    A.RandomGamma((70, 140)),
                    A.HueSaturationValue(8, 20, 15),
                ],
                p=cfg.photometric,
            ),
            A.OneOf(
                [A.GaussianBlur((3, 5)), A.MotionBlur(5), A.GaussNoise(std_range=(0.01, 0.05))],
                p=cfg.blur_noise,
            ),
            # Synthetic robustness augmentation, off by default. Not a substitute for real weather.
            A.OneOf(
                [A.RandomFog(fog_coef_range=(0.1, 0.35)), A.RandomRain(blur_value=3)],
                p=cfg.synthetic_weather,
            ),
        ]
    )


def eval_transform(height: int, width: int) -> A.Compose:
    return A.Compose(
        [
            A.Resize(
                height,
                width,
                interpolation=cv2.INTER_AREA,
                mask_interpolation=cv2.INTER_NEAREST,
            )
        ]
    )
