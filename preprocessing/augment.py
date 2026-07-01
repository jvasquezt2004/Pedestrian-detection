import cv2
import numpy as np


def augment_flip(img):
    return cv2.flip(img, 1)


def augment_brightness_contrast(img):
    alpha = np.random.uniform(0.85, 1.15)
    beta = np.random.uniform(-15, 15)
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def augment_gaussian_blur(img):
    kernel_size = np.random.choice([3, 5])
    return cv2.GaussianBlur(img, (kernel_size, kernel_size), 0)


def augment_noise(img):
    noise = np.random.randn(*img.shape).astype(np.float64) * 15
    noisy = img.astype(np.float64) + noise
    return np.clip(noisy, 0, 255).astype(np.uint8)


def augment_saturation(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] *= np.random.uniform(0.7, 1.3)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


AUGMENTATIONS = [
    ("flip", augment_flip),
    ("brightness", augment_brightness_contrast),
    ("blur", augment_gaussian_blur),
    ("noise", augment_noise),
    ("saturation", augment_saturation),
]


def augment_image(img, augmentations=None):
    if augmentations is None:
        augmentations = AUGMENTATIONS
    results = []
    for name, fn in augmentations:
        results.append((name, fn(img)))
    return results
