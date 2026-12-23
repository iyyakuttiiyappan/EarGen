"""Smoke tests for the improved EarSynth bundle."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image


class TestArcFaceLoss:
    def setup_method(self):
        from models.encoder import ArcFaceLoss
        self.loss_fn = ArcFaceLoss(embedding_dim=64, num_classes=10, scale=32.0, margin=0.5)

    def test_output_is_scalar(self):
        embs = F.normalize(torch.randn(8, 64), p=2, dim=1)
        labels = torch.randint(0, 10, (8,))
        loss = self.loss_fn(embs, labels)
        assert loss.ndim == 0

    def test_loss_is_finite(self):
        embs = torch.randn(4, 64)
        labels = torch.randint(0, 10, (4,))
        assert np.isfinite(self.loss_fn(embs, labels).item())


class TestEarIDEncoder:
    def setup_method(self):
        from models.encoder import EarIDEncoder
        self.encoder = EarIDEncoder(backbone="simple_cnn", embedding_dim=128, pretrained=False)

    def test_output_shape(self):
        x = torch.randn(4, 3, 128, 128)
        embs = self.encoder(x)
        assert embs.shape == (4, 128)

    def test_output_normalised(self):
        x = torch.randn(4, 3, 128, 128)
        embs = self.encoder(x, normalise=True)
        norms = embs.norm(p=2, dim=1)
        assert torch.allclose(norms, torch.ones(4), atol=1e-5)


class TestIdentityProjector:
    def setup_method(self):
        from models.diffusion import IdentityProjector
        self.projector = IdentityProjector(id_dim=128, num_tokens=4, output_dim=64)

    def test_output_shape(self):
        tokens = self.projector(torch.randn(3, 128))
        assert tokens.shape == (3, 4, 64)

    def test_dropout_mask(self):
        mask = torch.tensor([True, False, True, False])
        tokens = self.projector(torch.randn(4, 128), dropout_mask=mask)
        assert tokens[0].abs().max().item() == pytest.approx(0.0, abs=1e-6)
        assert tokens[1].abs().max().item() > 0.0


class TestTripletLoss:
    def setup_method(self):
        from models.diffusion import TripletIdentityLoss
        self.loss_fn = TripletIdentityLoss(margin=0.3)

    def test_zero_loss_when_well_separated(self):
        anchor = F.normalize(torch.tensor([[1.0, 0.0, 0.0, 0.0]]), p=2, dim=1)
        positive = F.normalize(torch.tensor([[0.99, 0.1, 0.0, 0.0]]), p=2, dim=1)
        negative = F.normalize(torch.tensor([[0.0, 0.0, 1.0, 0.0]]), p=2, dim=1)
        loss = self.loss_fn(anchor, positive, negative)
        assert loss.item() == pytest.approx(0.0, abs=1e-5)


class TestTammesSampling:
    def test_output_on_sphere(self):
        from generation.anchors import tammes_sample
        pts = tammes_sample(n_points=10, dim=16, n_iterations=40, seed=0)
        assert torch.allclose(pts.norm(p=2, dim=1), torch.ones(10), atol=1e-5)

    def test_exclusion_zone(self):
        from generation.anchors import apply_exclusion_zone
        anchors = F.normalize(torch.randn(20, 32), p=2, dim=1)
        real = F.normalize(torch.randn(5, 32), p=2, dim=1)
        filtered = apply_exclusion_zone(anchors, real, min_cosine_dist=0.20)
        if len(filtered) > 0:
            cos_dist = 1.0 - (filtered @ real.T)
            assert cos_dist.min().item() >= 0.20 - 1e-5


class TestPrepareHelpers:
    def test_discover_identities_by_directory(self, tmp_path: Path):
        from data.prepare import discover_identities
        root = tmp_path / "EarVN1.0"
        for person in ["001", "002"]:
            pdir = root / person
            pdir.mkdir(parents=True)
            for i in range(3):
                Image.fromarray(np.full((32, 32, 3), i * 10, dtype=np.uint8)).save(pdir / f"img_{i}.jpg")
        identities, summary = discover_identities(root, "EarVN1", strategy="auto", ignore_dirnames=[])
        assert len(identities) == 2
        assert summary["num_images"] == 6

    def test_make_closed_set_split(self):
        from data.prepare import make_closed_set_split
        identities = {f"id_{i}": [Path(f"x_{i}_{j}.jpg") for j in range(5)] for i in range(10)}
        train, holdout, stats = make_closed_set_split(identities, train_fraction=0.8, min_images=3, max_images=None, seed=42)
        assert len(train) + len(holdout) == 10
        assert stats["dropped_identities"] == 0


class TestDatasetLoading:
    def test_encoder_dataset_reads_manifest(self, tmp_path: Path):
        from data.dataset import EarEncoderDataset
        out_root = tmp_path / "out"
        processed = out_root / "processed" / "train" / "EarVN1__001"
        processed.mkdir(parents=True)
        Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(processed / "a.jpg")
        Image.fromarray(np.ones((64, 64, 3), dtype=np.uint8) * 255).save(processed / "b.jpg")
        manifests = out_root / "manifests"
        manifests.mkdir(parents=True)
        with open(manifests / "train_manifest.json", "w") as f:
            json.dump({"EarVN1__001": ["processed/train/EarVN1__001/a.jpg", "processed/train/EarVN1__001/b.jpg"]}, f)
        ds = EarEncoderDataset(manifests / "train_manifest.json", image_size=64, augment=False)
        x, y = ds[0]
        assert x.shape == (3, 64, 64)
        assert y == 0


class TestModelResolver:
    def test_detects_local_diffusers_dir(self, tmp_path: Path):
        from utils.model_resolver import is_diffusers_model_dir
        model_dir = tmp_path / "sd2"
        for name in ["tokenizer", "text_encoder", "vae", "unet", "scheduler"]:
            (model_dir / name).mkdir(parents=True, exist_ok=True)
        assert is_diffusers_model_dir(model_dir)

    def test_build_candidates_prefers_env_local_dir(self, tmp_path: Path, monkeypatch):
        from utils.model_resolver import build_model_source_candidates

        class Node(dict):
            def __getattr__(self, item):
                return self[item]

        model_dir = tmp_path / "weights" / "sd2"
        for name in ["tokenizer", "text_encoder", "vae", "unet", "scheduler"]:
            (model_dir / name).mkdir(parents=True, exist_ok=True)

        monkeypatch.setenv("EARSYNTH_SD_MODEL", str(model_dir))
        cfg = Node(
            diffusion=Node(
                base_model="sd2-community/stable-diffusion-2-1-base",
                base_model_fallbacks=["stabilityai/stable-diffusion-2-base"],
                base_model_local_dir=None,
                base_model_local_dir_fallbacks=[],
            )
        )
        candidates = build_model_source_candidates(cfg)
        assert candidates[0]["source"] == str(model_dir.resolve())
        assert candidates[0]["is_local"] is True
        assert any(item["source"] == "sd2-community/stable-diffusion-2-1-base" for item in candidates)


class TestGenerationQuality:
    def test_strengthen_prompt(self):
        from generation.quality import strengthen_prompt
        prompt = strengthen_prompt(
            "a close-up ear photo",
            prompt_prefix="single clear ear",
            prompt_suffix="realistic anatomy",
        )
        assert "single clear ear" in prompt
        assert "a close-up ear photo" in prompt
        assert "realistic anatomy" in prompt

    def test_single_ear_score_prefers_single_shape(self):
        from generation.quality import single_ear_visual_metrics

        single = np.zeros((128, 128, 3), dtype=np.uint8)
        double = np.zeros((128, 128, 3), dtype=np.uint8)
        cv2.ellipse(single, (64, 64), (24, 40), 0, 0, 360, (220, 190, 170), -1)
        cv2.ellipse(double, (44, 64), (20, 34), 0, 0, 360, (220, 190, 170), -1)
        cv2.ellipse(double, (84, 64), (20, 34), 0, 0, 360, (220, 190, 170), -1)

        single_score = single_ear_visual_metrics(single)["single_ear_score"]
        double_score = single_ear_visual_metrics(double)["single_ear_score"]
        assert single_score > double_score


class TestFilteringHelpers:
    def test_generation_score_filter(self, tmp_path: Path):
        from filtering.filter import generation_score_filter

        score_path = tmp_path / "scores.json"
        score_path.write_text(json.dumps({
            "generated/a.jpg": {"target_identity_cosine": 0.5, "visual_clarity_score": 0.7},
            "generated/b.jpg": {"target_identity_cosine": 0.1, "visual_clarity_score": 0.8},
            "generated/c.jpg": {"target_identity_cosine": 0.6, "visual_clarity_score": 0.2},
        }))
        manifest = {"syn_id_0001": ["generated/a.jpg", "generated/b.jpg", "generated/c.jpg"]}
        filtered, stats = generation_score_filter(
            manifest,
            score_path,
            min_target_identity_cosine=0.2,
            min_visual_clarity_score=0.3,
        )
        assert filtered == {"syn_id_0001": ["generated/a.jpg"]}
        assert stats["removed_low_target_identity"] == 1
        assert stats["removed_low_visual_clarity"] == 1

    def test_rescue_manifest_from_generation_scores(self):
        from filtering.filter import rescue_manifest_from_generation_scores

        manifest = {
            "syn_id_0001": ["generated/a.jpg", "generated/b.jpg", "generated/c.jpg"],
            "syn_id_0002": ["generated/d.jpg", "generated/e.jpg"],
        }
        score_map = {
            "generated/a.jpg": {"combined_selection_score": 0.80, "target_identity_cosine": 0.55, "visual_clarity_score": 0.70},
            "generated/b.jpg": {"combined_selection_score": 0.60, "target_identity_cosine": 0.40, "visual_clarity_score": 0.50},
            "generated/c.jpg": {"combined_selection_score": 0.20, "target_identity_cosine": 0.05, "visual_clarity_score": 0.10},
            "generated/d.jpg": {"combined_selection_score": 0.75, "target_identity_cosine": 0.52, "visual_clarity_score": 0.62},
            "generated/e.jpg": {"combined_selection_score": 0.15, "target_identity_cosine": 0.02, "visual_clarity_score": 0.12},
        }
        rescued, stats = rescue_manifest_from_generation_scores(
            manifest,
            score_map,
            keep_top_per_id=2,
            min_target_identity_cosine=0.10,
            min_visual_clarity_score=0.30,
            force_keep_best_if_still_empty=False,
        )
        assert rescued == {
            "syn_id_0001": ["generated/a.jpg", "generated/b.jpg"],
            "syn_id_0002": ["generated/d.jpg"],
        }
        assert stats["fallback_rescued_ids"] == 2
        assert stats["fallback_rescued_images"] == 3


class TestEvaluationHelpers:
    def test_synthetic_training_is_feasible(self):
        from evaluation.evaluate import synthetic_training_is_feasible

        ok, reason = synthetic_training_is_feasible({"num_ids": 4, "num_images": 20}, min_ids=2, min_images=8)
        assert ok is True
        assert reason == "ok"

    def test_synthetic_training_is_not_feasible_when_empty(self):
        from evaluation.evaluate import synthetic_training_is_feasible

        ok, reason = synthetic_training_is_feasible({"num_ids": 0, "num_images": 0}, min_ids=2, min_images=8)
        assert ok is False
        assert "num_ids=0" in reason


    def test_split_real_manifest_for_adaptation_keeps_train_and_val(self):
        from evaluation.evaluate import _split_real_manifest_for_adaptation

        real_manifest = {
            "id_a": [f"a_{i}.jpg" for i in range(6)],
            "id_b": [f"b_{i}.jpg" for i in range(5)],
        }
        train_manifest, val_manifest = _split_real_manifest_for_adaptation(
            real_manifest,
            val_fraction=0.20,
            min_val_images_per_id=2,
            max_val_images_per_id=2,
            max_train_images_per_id=8,
            seed=42,
        )
        assert len(train_manifest["id_a"]) == 4
        assert len(val_manifest["id_a"]) == 2
        assert len(train_manifest["id_b"]) == 3
        assert len(val_manifest["id_b"]) == 2

    def test_metric_delta(self):
        from evaluation.evaluate import _metric_delta

        delta = _metric_delta(
            {"rank1": 0.60, "eer": 0.20, "tar_at_far_0_1": 0.45},
            {"rank1": 0.50, "eer": 0.25, "tar_at_far_0_1": 0.30},
        )
        assert delta["rank1_delta"] == pytest.approx(0.10)
        assert delta["eer_delta"] == pytest.approx(-0.05)
        assert delta["tar_at_far_0_1_delta"] == pytest.approx(0.15)


class TestIdentityPreservingGeneration:
    def test_build_identity_preserving_candidate_preserves_size(self):
        from generation.id_preserving import build_identity_preserving_candidate

        img = np.full((128, 128, 3), 180, dtype=np.uint8)
        cv2.ellipse(img, (64, 64), (24, 42), 0, 0, 360, (220, 190, 170), -1)
        out = build_identity_preserving_candidate(
            img,
            rng=__import__('random').Random(123),
            aug_cfg={
                'rotation_limit': 5.0,
                'translate_fraction': 0.02,
                'scale_min': 0.98,
                'scale_max': 1.02,
                'perspective_fraction': 0.01,
                'brightness_limit': 0.05,
                'contrast_limit': 0.05,
                'saturation_limit': 0.03,
                'hue_shift_limit': 2.0,
                'gaussian_noise_std': 0.005,
                'gaussian_blur_p': 0.0,
                'clahe_p': 0.0,
                'sharpen_p': 0.0,
                'jpeg_quality_min': 95,
                'jpeg_quality_max': 95,
            },
        )
        assert out.size == (128, 128)


class TestEvaluationManifestMerge:
    def test_real_and_synthetic_same_identity_are_merged(self):
        real_train_manifest = {"EarVN1__001": ["real/a.jpg", "real/b.jpg"]}
        synthetic_train_manifest = {"EarVN1__001": ["syn/c.jpg"], "EarVN1__002": ["syn/d.jpg"]}
        adaptation_train_manifest = {iid: list(paths) for iid, paths in real_train_manifest.items()}
        for iid, paths in synthetic_train_manifest.items():
            existing = list(adaptation_train_manifest.get(iid, []))
            combined = existing + [p for p in paths if p not in existing]
            adaptation_train_manifest[iid] = combined
        assert adaptation_train_manifest == {
            "EarVN1__001": ["real/a.jpg", "real/b.jpg", "syn/c.jpg"],
            "EarVN1__002": ["syn/d.jpg"],
        }
