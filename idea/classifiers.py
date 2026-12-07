"""
Classifiers explained by IDEA.

For a target class k, IDEA only needs the binary response p(y=1|x) = sigmoid(logit_k(x) / temperature), computed by
`TargetClassifier` from images in [0, 1].

Names (config.classifier.name):
    celeba_smiling_resnet18  ResNet-18 trained on CelebA-HQ smiling / non-smiling images with mouth augmentations (Sec. 4.1.1)
    canonical_cnn            6-layer CNN trained on tagged taxi / cucumber images (Sec. 4.1.2)
    nf_resnet50              timm nf_resnet50.ra2_in1k pretrained on ImageNet
    inception_v3             torchvision Inception-V3 pretrained on ImageNet
    mobilenet_v2             torchvision MobileNetV2 pretrained on ImageNet
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CanonicalCNN(nn.Module):
    """fully convolutional CNN of the tag-bias experiment (as in Visual-TCAV), one output logit"""

    def __init__(self, in_channels=3, num_outputs=1):
        super().__init__()
        widths = [in_channels, 32, 64, 128, 256, 512, 1024]
        for i in range(6):
            setattr(self, f'conv_{i + 1}', nn.Conv2d(widths[i], widths[i + 1], kernel_size=3, padding=1))
        self.output_layer = nn.Linear(1024, num_outputs)

    def forward(self, x):
        for i in range(1, 6):
            x = F.max_pool2d(F.relu(getattr(self, f'conv_{i}')(x)), 2)
        x = F.relu(self.conv_6(x))
        return self.output_layer(F.adaptive_avg_pool2d(x, 1).flatten(1))

def imagenet_categories():
    return models.Inception_V3_Weights.IMAGENET1K_V1.meta["categories"]


def imagenet_class_index(class_name):
    """index of an ImageNet class given its name, e.g. 'fire_engine' -> 555"""
    name = class_name.replace("_", " ")
    if name not in imagenet_categories():
        raise ValueError(f"Unknown ImageNet class: {class_name}")
    return imagenet_categories().index(name)


def build_model(name, class_name=None, checkpoint=None, device='cpu'):
    """
    :return: (classifier in eval mode, index of the target class among its outputs, input normalization)
    """
    imagenet_norm = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    if name == 'celeba_smiling_resnet18':
        model = models.resnet18()
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        label = 1
        normalize = transforms.Compose([transforms.Resize((256, 256)), transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3)])
    elif name == 'canonical_cnn':
        model = CanonicalCNN()
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        label, normalize = 0, nn.Identity()
    elif name == 'nf_resnet50':
        import timm
        model = timm.create_model('nf_resnet50.ra2_in1k', pretrained=True)
        label = imagenet_class_index(class_name)
        normalize = transforms.Compose([transforms.Resize(256), imagenet_norm])
    elif name == 'inception_v3':
        model = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1)
        label = imagenet_class_index(class_name)
        normalize = transforms.Compose([transforms.Resize(299), imagenet_norm])
    elif name == 'mobilenet_v2':
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        label = imagenet_class_index(class_name)
        normalize = transforms.Compose([transforms.Resize(224), imagenet_norm])
    else:
        raise ValueError(f"Unknown classifier: {name}")
    return model.to(device).eval(), label, normalize


class TargetClassifier:
    """p(y=1|x) = sigmoid(logit_k(x) / temperature) of a classifier for its target class k, for images in [0, 1]"""

    def __init__(self, name, class_name=None, checkpoint=None, temperature=1.0, device='cpu'):
        self.model, self.label, self.normalize = build_model(name, class_name, checkpoint, device)
        self.temperature = temperature

    def probs(self, images):
        """sigmoid(logits / temperature) of all outputs, [B, num_outputs]"""
        return torch.sigmoid(self.model(self.normalize(images)) / self.temperature)

    @torch.no_grad()
    def __call__(self, images):
        """p(y=1|x), [B]"""
        return self.probs(images)[:, self.label]

    @classmethod
    def from_config(cls, config):
        c = config.classifier
        return cls(c.name, config.data.class_name, c.checkpoint, c.temperature, config.device)
