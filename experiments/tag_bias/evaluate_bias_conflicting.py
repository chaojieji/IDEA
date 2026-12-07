"""
Error rates of the tag-bias CNNs on the bias-conflicting test set, whose images carry the other class's tag
(Sec. 4.1.2, Table 1, first row). A prediction is sigmoid(logit) > 0.5 (taxi = 0, cucumber = 1).

Example:
    python -m experiments.tag_bias.evaluate_bias_conflicting --root data/tag_bias --tag_rates 0 25 50 75 100
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch

from idea.classifiers import CanonicalCNN
from idea.data import list_images

CLASSES = ('cab', 'cucumber')  # label 0 and 1 of the CNNs


def load_images(folder, size=224):
    """RGB images in [0, 1] as a [N, 3, size, size] tensor (central square crop, resized if needed)"""
    images = []
    for name in list_images(folder):
        img = cv2.imread(os.path.join(folder, name))[..., ::-1].astype(np.float32) / 255
        side = min(img.shape[:2])
        top, left = (img.shape[0] - side) // 2, (img.shape[1] - side) // 2
        img = img[top:top + side, left:left + side]
        if side != size:
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        images.append(np.ascontiguousarray(img))
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=os.path.join('data', 'tag_bias'),
                        help='folder with bias_conflicting/ and models/')
    parser.add_argument('--tag_rates', type=int, nargs='+', default=[0, 25, 50, 75, 100])
    parser.add_argument('--out', default=None, help='optional JSON file for the results')
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    images, labels = [], []
    for label, class_name in enumerate(CLASSES):
        x = load_images(os.path.join(args.root, 'bias_conflicting', class_name))
        images.append(x)
        labels += [label] * len(x)
    images, labels = torch.cat(images), torch.tensor(labels)
    print(f"{len(labels)} bias-conflicting test images")

    results = {}
    for rate in args.tag_rates:
        model = CanonicalCNN().to(device)
        model.load_state_dict(torch.load(os.path.join(args.root, 'models', f'canonical_cnn_tag_{rate}.pth'),
                                         map_location=device))
        model.eval()
        pred = torch.cat([(torch.sigmoid(model(x.to(device)))[:, 0] > 0.5).long().cpu() for x in images.split(64)])
        wrong = (pred != labels).float()
        results[rate] = {'error_rate': wrong.mean().item(),
                         **{f'error_rate_{c}': wrong[labels == i].mean().item() for i, c in enumerate(CLASSES)}}
        print(f"tag rate {rate:3d}%: error rate {results[rate]['error_rate']:.2f}  "
              + "  ".join(f"({c} {results[rate][f'error_rate_{c}']:.2f})" for c in CLASSES))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(results, f, indent=2)


if __name__ == '__main__':
    main()
