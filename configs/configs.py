"""
Experiment presets. Select one with `python main.py --config configs/configs.py:<preset>`:

    celeba_smiling  CelebA-HQ smile classifier, concept "mouth" (Sec. 4.1.1); data in data/celeba_smiling
    tag_bias        taxi / cucumber CNNs trained with tags, concept "tag" (Sec. 4.1.2); data in data/tag_bias
    imagenet        pretrained ImageNet classifier, concepts in configs/imagenet_concepts.py

Any field can be overridden on the command line, e.g. `--config.seed=1` or `--config.data.tag_rate=25`.
"""
import os

import ml_collections
import torch

DATA_ROOT = os.environ.get('IDEA_DATA_ROOT', './data')


def get_config(preset='celeba_smiling'):
    config = ml_collections.ConfigDict()
    config.seed = 0
    config.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config.results_dir = './results'

    config.data = data = ml_collections.ConfigDict()
    data.data_root = DATA_ROOT
    # x = concept and z = context if True, else x = context and z = concept; results are reported for both either way
    data.concept_as_x = False
    data.fine_grained_mask = False  # False: box (coarse) masks, as in Sec. 4.1
    data.p_y = (0.5, 0.5)  # every batch is resampled to this class ratio ...
    data.threshold = 0.5  # ... using the classifier's predictions p(y=1|x) > threshold
    # [positive, negative] image folders and their mask folders, set by resolve_paths
    data.image_dirs = ['', '']
    data.mask_dirs = ['', '']

    config.classifier = classifier = ml_collections.ConfigDict()
    classifier.checkpoint = ''
    classifier.temperature = 1.0  # p(y=1|x) = sigmoid(logit / temperature)

    config.estimator = estimator = ml_collections.ConfigDict()
    estimator.feature_dim = 512  # CLIP ViT-B/32 image embedding
    estimator.embed_dim = 32
    estimator.sinkhorn_iters = 100
    estimator.sinkhorn_damping = 0.1

    config.optim = optim = ml_collections.ConfigDict()
    optim.lr = 1e-3
    optim.batch_size = 256
    optim.patience = 10  # stop after this many iterations without a lower loss

    if preset == 'celeba_smiling':
        data.dataset = 'celeba_smiling'
        data.class_name = 'smiling'
        data.concept = 'mouth'
        data.image_size = 256
        data.mask_layout = 'per_concept'
        classifier.name = 'celeba_smiling_resnet18'
    elif preset == 'tag_bias':
        data.dataset = 'tag_bias'
        data.class_name = 'cucumber'  # p(y=1|x) is the CNN's probability of cucumber (taxi: y=0)
        data.concept = 'tag'
        data.image_size = 224
        data.mask_layout = 'same_name'
        data.tag_rate = 0  # tagging rate (%) of the classifier's training set: 0, 25, 50, 75 or 100
        classifier.name = 'canonical_cnn'
    elif preset == 'imagenet':
        data.dataset = 'ILSVRC2012'
        data.class_name = 'all'  # an ImageNet class such as 'fire_engine', or 'all' (configs/imagenet_concepts.py)
        data.concept = 'all'  # a concept of the class, or 'all'
        data.image_size = 299
        data.mask_layout = 'per_concept'
        classifier.name = 'nf_resnet50'
    else:
        raise ValueError(f"Unknown preset '{preset}'")
    return config


def resolve_paths(config):
    """set the image, mask and checkpoint paths of the selected class / concept (call after command-line overrides)"""
    data, root = config.data, config.data.data_root
    if data.dataset == 'celeba_smiling':
        base = os.path.join(root, 'celeba_smiling')
        data.image_dirs = [os.path.join(base, 'images')]
        data.mask_dirs = [os.path.join(base, 'masks')]
        default_checkpoint = os.path.join(base, 'resnet18_smiling.pth')
    elif data.dataset == 'tag_bias':
        base = os.path.join(root, 'tag_bias')
        data.image_dirs = [os.path.join(base, 'test', c) for c in ('cab', 'cucumber')]
        data.mask_dirs = [p + '_tag_region' for p in data.image_dirs]
        default_checkpoint = os.path.join(base, 'models', f'canonical_cnn_tag_{data.tag_rate}.pth')
    elif data.dataset == 'ILSVRC2012':
        base = os.path.join(root, 'ILSVRC2012')
        data.image_dirs = [os.path.join(base, data.class_name),
                           os.path.join(base, 'concept_images', f'{data.concept}_forClass_{data.class_name}')]
        data.mask_dirs = [p + '_anno' for p in data.image_dirs]
        default_checkpoint = ''
    else:
        raise ValueError(f"Unknown dataset {data.dataset}")
    if not config.classifier.checkpoint:
        config.classifier.checkpoint = default_checkpoint
    return config
