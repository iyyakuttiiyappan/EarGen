import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.prepare import infer_ear_side, preprocess_image, PassthroughDetector
from training.metric_learning import BalancedIdentityBatchSampler, BatchHardTripletLoss


def test_infer_ear_side_from_filename_tokens(tmp_path: Path):
    left = tmp_path / 'subject_001_left_01.jpg'
    right = tmp_path / 'subject_001_R_02.jpg'
    left.touch()
    right.touch()
    assert infer_ear_side(left) == 'left'
    assert infer_ear_side(right) == 'right'


def test_preprocess_image_canonical_flips_right_to_left(tmp_path: Path):
    arr = np.zeros((32, 48, 3), dtype=np.uint8)
    arr[:, :12] = 255
    src = tmp_path / 'subject_right.jpg'
    Image.fromarray(arr).save(src)
    out = preprocess_image(src, PassthroughDetector(), target_size=32, side='right', canonical_side='left')
    assert out is not None
    assert out[:, -8:].mean() > out[:, :8].mean()


def test_balanced_identity_batch_sampler_groups_samples_per_identity():
    labels = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    sampler = BalancedIdentityBatchSampler(labels, batch_size=6, samples_per_identity=3, seed=7, num_batches=1)
    batch = next(iter(sampler))
    batch_labels = [labels[i] for i in batch]
    unique = sorted(set(batch_labels))
    assert len(unique) == 2
    for u in unique:
        assert batch_labels.count(u) == 3


def test_batch_hard_triplet_loss_prefers_separated_embeddings():
    loss_fn = BatchHardTripletLoss(margin=0.2)
    good = torch.tensor([
        [1.0, 0.0],
        [0.9, 0.1],
        [0.0, 1.0],
        [0.1, 0.9],
    ], dtype=torch.float32)
    bad = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.7, 0.7],
        [0.7, 0.7],
    ], dtype=torch.float32)
    labels = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    assert loss_fn(good, labels).item() < loss_fn(bad, labels).item()



def test_structure_similarity_prefers_same_image():
    from generation.id_preserving import _structure_similarity
    src = np.zeros((64, 64, 3), dtype=np.uint8)
    src[:, 20:44] = 180
    same = Image.fromarray(src.copy())
    diff = Image.fromarray(np.rot90(src).copy())
    assert _structure_similarity(src, same) > _structure_similarity(src, diff)


def test_identity_disjoint_split_keeps_validation_ids_separate(tmp_path: Path):
    from training.train_encoder import _identity_disjoint_split
    manifest = {f"id_{i}": [f"x/{i}_{j}.jpg" for j in range(3)] for i in range(12)}
    train_manifest, val_manifest = _identity_disjoint_split(manifest, val_fraction=0.25, min_val_ids=3, seed=7)
    assert set(train_manifest).isdisjoint(set(val_manifest))
    assert len(val_manifest) >= 3


def test_side_sample_helpers_accept_mirrored_and_dict_records():
    from training.train_side_classifier import _sample_label, _sample_path_label_flip, _split_samples

    samples = [
        ("a.jpg", 0),
        ("a.jpg", 1, True),
        {"path": "b.jpg", "side": "left", "force_flip": False},
        {"image_path": "c.jpg", "label": 1},
    ]
    assert _sample_label(samples[0]) == 0
    assert _sample_label(samples[1]) == 1
    assert _sample_label(samples[2]) == 0
    assert _sample_path_label_flip(samples[3]) == ("c.jpg", 1, False)

    train, val = _split_samples(samples, val_fraction=0.25, seed=7)
    assert len(train) + len(val) == len(samples)
    assert sum(1 for s in train + val if _sample_label(s) == 0) == 2
    assert sum(1 for s in train + val if _sample_label(s) == 1) == 2
