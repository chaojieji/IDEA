"""
Concept (V) and context (B) images built from an image and the mask of a concept (paper Sec. 3.2.2).

Coarse masks (default): V is the square around the bounding box of the mask, zoomed to 256x256; B is the original
image with that square set to zero.
Fine-grained masks: V keeps only the mask's pixels of the zoomed square; B keeps only the pixels outside the mask,
zoomed in the same way.
"""
import numpy as np
import torch
from PIL import Image

ZOOM_SIZE = (256, 256)


def binarize_mask(mask):
    """snap a resized 0-255 mask back to {0, 255}; values in between keep their grey level"""
    mask = mask.clone()
    mask[mask > 200] = 255
    mask[mask < 50] = 0
    return mask


def square_box(mask):
    """(y1, y2, x1, x2) of the square around the bounding box of mask > 0, clipped to the image"""
    ys, xs = np.where(np.asarray(mask) > 0)
    if len(xs) == 0:
        raise ValueError("Mask has no highlighted region")
    half = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1) // 2
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    h, w = mask.shape
    return max(cy - half, 0), min(cy + half + 1, h), max(cx - half, 0), min(cx + half + 1, w)


def crop_and_zoom(image, mask, out_size=ZOOM_SIZE):
    """
    crop the square around a mask and resize it

    :param image: [3, H, W] float tensor in [0, 1]
    :param mask: [H, W] tensor, > 0 inside the concept
    :param out_size: (W, H) of the output
    :return: zoomed image [3, *out_size] in [0, 1], zoomed mask [*out_size] (uint8 values, nearest neighbour),
             box (y1, y2, x1, x2)
    """
    mask_np = mask.cpu().numpy()
    y1, y2, x1, x2 = box = square_box(mask_np)
    crop = image.permute(1, 2, 0).cpu().numpy()[y1:y2, x1:x2]
    zoomed = Image.fromarray((crop * 255).astype(np.uint8)).resize(out_size, resample=Image.BILINEAR)
    zoomed_mask = Image.fromarray(mask_np[y1:y2, x1:x2].astype(np.uint8)).resize(out_size, resample=Image.NEAREST)
    zoomed = torch.from_numpy(np.array(zoomed)).permute(2, 0, 1).float() / 255.0
    return zoomed, torch.from_numpy(np.array(zoomed_mask)).long(), box


def zero_box(image, box):
    """copy of the image with the box set to zero"""
    y1, y2, x1, x2 = box
    out = image.clone()
    out[:, y1:y2, x1:x2] = 0
    return out


def concept_and_context(image, mask, fine_grained=False):
    """
    :param image: [3, H, W] in [0, 1]
    :param mask: [H, W] binarized mask (255 inside the concept)
    :param fine_grained: False for the box (coarse) mode used in Sec. 4.1
    :return: concept image V [3, 256, 256], context image B ([3, H, W] coarse, [3, 256, 256] fine-grained)
    """
    concept, zoomed_mask, box = crop_and_zoom(image, mask)
    if not fine_grained:
        return concept, zero_box(image, box)
    concept = concept * (zoomed_mask == 255)
    context, zoomed_inverse, _ = crop_and_zoom(image, 255 - mask)
    return concept, context * (zoomed_inverse == 255)


def concept_and_context_batch(images, masks, fine_grained=False):
    """batched concept_and_context on the device of the images"""
    pairs = [concept_and_context(img, m, fine_grained) for img, m in zip(images, masks)]
    concepts = torch.stack([v for v, _ in pairs]).to(images.device)
    contexts = torch.stack([b for _, b in pairs]).to(images.device)
    return concepts, contexts
