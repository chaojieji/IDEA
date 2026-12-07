"""
Images and concept masks for IDEA, and the resampling of every batch to the target p(y).

A dataset is given by a list of image folders and the matching mask folders (positive and negative images, paper Sec.
3.2.2). An image is used if its mask for the concept exists. Masks are grayscale PNGs with 255 inside the concept.
"""
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from idea.images import binarize_mask

IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp')


def list_images(folder):
    """sorted file names of the images in a folder"""
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTENSIONS))


def mask_path(mask_dir, image_name, concept, layout='per_concept'):
    """
    path of the mask of a concept for an image (the file might not exist)

    layouts:
        per_concept  <mask_dir>/<stem>_<concept>.png
        celeba       <mask_dir>/<stem // 2000>/<stem:05d>_<concept>.png (CelebAMask-HQ release)
        same_name    <mask_dir>/<image name>, one concept per folder (tag-bias data)
    """
    stem = os.path.splitext(image_name)[0]
    if layout == 'per_concept':
        return os.path.join(mask_dir, f"{stem}_{concept}.png")
    if layout == 'celeba':
        return os.path.join(mask_dir, str(int(stem) // 2000), f"{int(stem):05d}_{concept}.png")
    if layout == 'same_name':
        return os.path.join(mask_dir, image_name)
    raise ValueError(f"Unknown mask layout {layout}")


class ConceptDataset(Dataset):
    """(image in [0, 1] [3, S, S], binarized mask [S, S] with 255 inside the concept, image name)"""

    def __init__(self, image_dirs, mask_dirs, concept, image_size, mask_layout='per_concept'):
        self.samples = []
        for image_dir, mask_dir in zip(image_dirs, mask_dirs):
            for name in list_images(image_dir):
                path = mask_path(mask_dir, name, concept, mask_layout)
                if os.path.exists(path):
                    self.samples.append((os.path.join(image_dir, name), path))
        self.image_transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=Image.BILINEAR),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Resize((image_size, image_size), interpolation=Image.NEAREST)

    @classmethod
    def from_config(cls, config):
        d = config.data
        return cls(d.image_dirs, d.mask_dirs, d.concept, d.image_size, d.mask_layout)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, mask_file = self.samples[idx]
        image = self.image_transform(Image.open(image_path).convert('RGB'))
        mask = self.mask_transform(Image.open(mask_file).convert('L'))
        mask = binarize_mask(torch.from_numpy(np.array(mask, dtype=np.int64)))
        return image, mask, os.path.basename(image_path)


def subsample_to_distribution(labels, p_y, num_samples):
    """
    indices (without replacement, shuffled) of num_samples binary labels drawn in the proportions p_y

    :param labels: [N] tensor of 0 / 1
    :param p_y: (p0, p1)
    """
    counts = torch.round(torch.as_tensor(p_y, dtype=torch.float) * num_samples).long()
    selected = []
    for y in (0, 1):
        idx = (labels == y).nonzero(as_tuple=True)[0]
        selected.append(idx[torch.randperm(len(idx))[:min(counts[y].item(), len(idx))]])
    selected = torch.cat(selected)
    return selected[torch.randperm(len(selected))]


def resample_batch(images, classifier, p_y, threshold):
    """
    indices of a sub-batch whose classes, predicted as p(y=1|x) > threshold, follow p_y; None (keep the whole batch)
    if one predicted class has at most one image
    """
    labels = (classifier(images).cpu() > threshold).long()
    num_pos = labels.sum().item()
    if min(num_pos, len(labels) - num_pos) <= 1:
        return None
    num_samples = int(min(num_pos / p_y[1], (len(labels) - num_pos) / p_y[0]))
    return subsample_to_distribution(labels, p_y, num_samples)
