"""
Sanity check of the smile classifier's compositional logic (Sec. 4.1.1): p(y_hat | .) = mean of max(p, 1 - p), with
p = p(smiling | .), on the test images (V, B) and on IDEA's concept images V and context images B of "mouth".

Example:
    python -m experiments.celeba_smiling.evaluate_classifier --data data/celeba_smiling
"""
import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from idea.classifiers import TargetClassifier
from idea.data import list_images
from idea.images import binarize_mask, concept_and_context

to_tensor = transforms.Compose([transforms.Resize((256, 256), interpolation=Image.BILINEAR), transforms.ToTensor()])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', default=os.path.join('data', 'celeba_smiling'), help='folder with images/, masks/, labels.csv')
    parser.add_argument('--checkpoint', default=None, help='default: <data>/resnet18_smiling.pth')
    parser.add_argument('--batch_size', type=int, default=128)
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    classifier = TargetClassifier('celeba_smiling_resnet18', device=device,
                                  checkpoint=args.checkpoint or os.path.join(args.data, 'resnet18_smiling.pth'))
    with open(os.path.join(args.data, 'labels.csv')) as f:
        smiling = {row['image']: row['smiling'] == '1' for row in csv.DictReader(f)}

    probs = {'V, B (all images)': [], 'V, B': [], 'V': [], 'B': []}
    labels = {k: [] for k in probs}
    names = list_images(os.path.join(args.data, 'images'))
    for i in range(0, len(names), args.batch_size):
        batch = {k: [] for k in probs}
        for name in names[i:i + args.batch_size]:
            image = to_tensor(Image.open(os.path.join(args.data, 'images', name)).convert('RGB'))
            groups = {'V, B (all images)': image}
            mask_file = os.path.join(args.data, 'masks', f"{os.path.splitext(name)[0]}_mouth.png")
            if os.path.exists(mask_file):
                mask = binarize_mask(torch.from_numpy(np.array(Image.open(mask_file).convert('L'), dtype=np.int64)))
                groups['V, B'] = image
                groups['V'], groups['B'] = concept_and_context(image, mask)
            for k, x in groups.items():
                batch[k].append(x)
                labels[k].append(smiling[name])
        for k, xs in batch.items():
            if xs:
                probs[k].append(classifier(torch.stack(xs).to(device)).cpu())

    print(f"{'input':<18} {'images':>6}  p(y_hat|.)  accuracy")
    for k in probs:
        p, y = torch.cat(probs[k]).numpy(), np.array(labels[k])
        print(f"{k:<18} {len(p):>6}  {np.maximum(p, 1 - p).mean():10.2f}  {((p > 0.5) == y).mean():8.1%}")


if __name__ == '__main__':
    main()
