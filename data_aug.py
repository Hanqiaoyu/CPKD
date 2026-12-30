import torch
import torchvision.transforms.functional as TF
import random

class Random_Bright_rotation:
    def __init__(self, brightness_range=(0.9, 1.1),angle_range=(-15, 15)):
        self.brightness_range = brightness_range
        self.angle_range = angle_range

    def __call__(self, image: torch.Tensor):
        # image: [C, D, H, W]
        factor = random.uniform(*self.brightness_range)
        angle = random.uniform(*self.angle_range)
        c, h, w, d = image.shape
        for i in range(d):
            slice_i = image[ :, :, :, i]  # [C, H, W]
            slice_i = TF.adjust_brightness(slice_i, factor)
            image[:,  :, :, i] = TF.rotate(slice_i, angle)
        return image


class RandomRotation3D:
    def __init__(self, angle_range=(-15, 15)):
        self.angle_range = angle_range

    def __call__(self, image: torch.Tensor):
        # image: [C, D, H, W]
        angle = random.uniform(*self.angle_range)
        c, d, h, w = image.shape
        for i in range(d):
            slice_i = image[:, i, :, :]
            image[:, i, :, :] = TF.rotate(slice_i, angle)
        return image
