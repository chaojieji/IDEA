"""
Decomposed concept scores of IDEA: uniqueness U, redundancy R and synergy S of a concept for a classifier's target class.

Examples:
    python main.py --config configs/configs.py:celeba_smiling
    python main.py --config configs/configs.py:tag_bias --config.data.tag_rate=25
    python main.py --config configs/configs.py:imagenet --config.data.class_name=fire_engine --config.data.concept=all

Each concept gives <results_dir>/<dataset>/<class>/<concept>.json (values in nats).
"""
import json
import logging
import os
import random
from datetime import datetime

import clip
import numpy as np
import torch
from absl import app, flags
from ml_collections.config_flags import config_flags
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from configs.configs import resolve_paths
from configs.imagenet_concepts import IMAGENET_CONCEPTS
from idea.classifiers import TargetClassifier
from idea.data import ConceptDataset, resample_batch
from idea.estimator import JointDistributionEstimator, pid_from_joint
from idea.images import concept_and_context_batch

FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", None, "Experiment preset, e.g. configs/configs.py:celeba_smiling.",
                                lock_config=True)
flags.mark_flags_as_required(["config"])

# input of the CLIP ViT-B/32 image encoder that embeds x and z for the distribution estimator
CLIP_PREPROCESS = transforms.Compose([
    transforms.Resize(224, interpolation=InterpolationMode.BICUBIC),
    transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def endless(loader):
    """iterate over the data loader indefinitely, reshuffling at every epoch"""
    while True:
        yield from loader


def pid_step(images, masks, classifier, clip_model, estimator, config):
    """
    loss and PID atoms of one batch

    :param images: [B, 3, H, W] in [0, 1]
    :param masks: [B, H, W] binarized concept masks
    :return: loss, dict of the atoms (unique_x, unique_z, redundancy, synergy), marginal error of q
    """
    concepts, contexts = concept_and_context_batch(images, masks, config.data.fine_grained_mask)
    x, z = (concepts, contexts) if config.data.concept_as_x else (contexts, concepts)

    with torch.no_grad():
        p_y_given_x, p_y_given_z, p_y_given_xz = (
            torch.stack([1 - p, p], dim=1) for p in (classifier(x), classifier(z), classifier(images)))
        feat_x = clip_model.encode_image(CLIP_PREPROCESS(x)).float()
        feat_z = clip_model.encode_image(CLIP_PREPROCESS(z)).float()

    q_xzy, marginal_error = estimator(feat_x, feat_z, p_y_given_x, p_y_given_z)
    p_y = torch.tensor(config.data.p_y, device=images.device)
    loss, atoms = pid_from_joint(q_xzy, p_y_given_x, p_y_given_z, p_y_given_xz, p_y)
    return loss, atoms, marginal_error


def train_estimator(dataset, classifier, clip_model, config):
    """
    train the distribution estimator until the loss has not improved for config.optim.patience iterations

    :return: record (iteration, loss and atoms) of the iteration with the lowest loss
    """
    loader = DataLoader(dataset, batch_size=config.optim.batch_size, shuffle=True, pin_memory=True, num_workers=4)
    e = config.estimator
    estimator = JointDistributionEstimator(e.feature_dim, len(config.data.p_y), e.embed_dim, e.sinkhorn_iters,
                                           e.sinkhorn_damping).to(config.device)
    optimizer = torch.optim.Adam(estimator.parameters(), lr=config.optim.lr)

    best, since_best = None, 0
    for it, (images, masks, _) in enumerate(endless(loader)):
        keep = resample_batch(images.to(config.device), classifier, config.data.p_y, config.data.threshold)
        if keep is not None:
            images, masks = images[keep], masks[keep]
        images, masks = images.to(config.device), masks.to(config.device)
        nonempty = (masks != 0).any(dim=2).any(dim=1)
        images, masks = images[nonempty], masks[nonempty]

        optimizer.zero_grad()
        loss, atoms, marginal_error = pid_step(images, masks, classifier, clip_model, estimator, config)
        loss.backward()
        optimizer.step()

        record = {'iteration': it, 'loss': loss.item(), **{k: v.item() for k, v in atoms.items()}}
        logging.info("iter %d  loss %.4f  marginal error %.4f  U_x %.4f  U_z %.4f  R %.4f  S %.4f", it, record['loss'],
                     marginal_error, record['unique_x'], record['unique_z'], record['redundancy'], record['synergy'])
        if best is None or record['loss'] < best['loss']:
            best, since_best = record, 0
        else:
            since_best += 1
        if since_best >= config.optim.patience:
            return best


def explain_concept(config, classifier, clip_model):
    """decomposed scores of config.data.concept for config.data.class_name, saved as JSON"""
    set_seed(config.seed)
    dataset = ConceptDataset.from_config(config)
    logging.info("%d images with a mask of '%s'", len(dataset), config.data.concept)
    best = train_estimator(dataset, classifier, clip_model, config)

    # x is the context and z the concept unless config.data.concept_as_x
    u_concept, u_context = ((best['unique_x'], best['unique_z']) if config.data.concept_as_x
                            else (best['unique_z'], best['unique_x']))
    result = {
        'dataset': config.data.dataset, 'class_name': config.data.class_name, 'concept': config.data.concept,
        'classifier': config.classifier.name, 'seed': config.seed, 'num_images': len(dataset), 'unit': 'nats',
        'U_concept': u_concept, 'U_context': u_context, 'R': best['redundancy'], 'S': best['synergy'],
        'W': u_concept + best['redundancy'] + best['synergy'],
        'best_record': best,
    }
    out_dir = os.path.join(config.results_dir, config.data.dataset, config.data.class_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, config.data.concept.replace('/', '_') + '.json')
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    logging.info("U %.3f  R %.3f  S %.3f  W %.3f  -> %s", u_concept, result['R'], result['S'], result['W'], out_path)
    return result


def class_concept_pairs(config):
    """(class, concept) pairs selected by the config; 'all' expands to configs/imagenet_concepts.py"""
    if config.data.dataset != 'ILSVRC2012':
        return [(config.data.class_name, config.data.concept)]
    classes = list(IMAGENET_CONCEPTS) if config.data.class_name == 'all' else [config.data.class_name]
    return [(c, concept) for c in classes
            for concept in (IMAGENET_CONCEPTS[c] if config.data.concept == 'all' else [config.data.concept])]


def main(_):
    config = FLAGS.config
    log_dir = os.path.join(config.results_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    logging.getLogger().setLevel(logging.INFO)
    logging.getLogger().addHandler(
        logging.FileHandler(os.path.join(log_dir, f"log_{datetime.now():%Y-%m-%d_%H-%M-%S}.txt")))
    logging.info("Config:\n%s", config)

    clip_model, _ = clip.load("ViT-B/32", device=config.device)
    classifier, classifier_class = None, None
    for class_name, concept in class_concept_pairs(config):
        config.data.class_name, config.data.concept = class_name, concept
        resolve_paths(config)
        missing = [d for d in list(config.data.image_dirs) + list(config.data.mask_dirs) if not os.path.isdir(d)]
        if missing:
            logging.warning("Skipping concept '%s' of class '%s': missing folders %s", concept, class_name, missing)
            continue
        if classifier_class != class_name:  # the target class decides the classifier's output to explain
            classifier, classifier_class = TargetClassifier.from_config(config), class_name
        logging.info("Concept '%s' of class '%s'", concept, class_name)
        explain_concept(config, classifier, clip_model)


if __name__ == "__main__":
    app.run(main)
