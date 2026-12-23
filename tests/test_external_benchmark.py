import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.external_benchmark import (
    build_gallery_probe,
    compute_identification_metrics,
    compute_pair_metrics_sampled,
    compute_pair_metrics_conditioned_by_side,
    fuse_embedding_tensors,
    _quality_gate_manifest,
    compute_template_verification_metrics,
    _resolve_existing_external_dataset_dir,
    _resolve_models,
)
from data.prepare import _image_files


def test_compute_pair_metrics_sampled_separates_easy_embeddings():
    embs = torch.tensor([
        [1.0, 0.0],
        [0.98, 0.02],
        [0.0, 1.0],
        [0.02, 0.98],
    ], dtype=torch.float32)
    embs = torch.nn.functional.normalize(embs, p=2, dim=1)
    labels = np.array([0, 0, 1, 1])
    metrics = compute_pair_metrics_sampled(embs, labels, max_genuine_pairs=100, max_impostor_pairs=100, seed=7)
    assert metrics["status"] == "ok"
    assert metrics["eer"] < 0.10
    assert metrics["auc"] > 0.95


def test_build_gallery_probe_creates_nonempty_split():
    manifest = {
        "id_a": ["a1.jpg", "a2.jpg", "a3.jpg"],
        "id_b": ["b1.jpg", "b2.jpg"],
    }
    split = build_gallery_probe(manifest, gallery_images_per_id=1, probe_images_per_id=None, seed=3)
    assert split["num_ids"] == 2
    assert len(split["gallery_paths"]) == 2
    assert len(split["probe_paths"]) == 3


def test_compute_identification_metrics_rank1_on_easy_centroids():
    gallery = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
    ], dtype=torch.float32)
    probe = torch.tensor([
        [0.95, 0.05],
        [0.05, 0.95],
    ], dtype=torch.float32)
    gallery = torch.nn.functional.normalize(gallery, p=2, dim=1)
    probe = torch.nn.functional.normalize(probe, p=2, dim=1)
    metrics = compute_identification_metrics(gallery, ["id_a", "id_b"], probe, ["id_a", "id_b"])
    assert metrics["status"] == "ok"
    assert metrics["rank1"] == 1.0
    assert metrics["cmc"][0] == 1.0


def test_image_files_follows_symlinked_identity_dirs(tmp_path):
    root = tmp_path / "root"
    src = tmp_path / "real_users" / "user_001"
    src.mkdir(parents=True)
    (src / "img1.jpg").write_bytes(b"x")
    root.mkdir()
    (root / "user_001").symlink_to(src, target_is_directory=True)
    files = _image_files(root)
    assert len(files) == 1
    assert files[0].name == "img1.jpg"


def test_resolve_existing_external_dataset_dir_finds_descendant_with_images(tmp_path):
    class DummyCfg:
        pass
    cfg = DummyCfg()
    cfg.external_benchmark = {
        "data_root": str(tmp_path / "test_data"),
        "datasets": {"UERC": "UERC"},
    }
    cfg.paths = type("Paths", (), {"datasets": {"UERC": "UERC"}})()
    data_root = tmp_path / "test_data" / "UERC" / "subjects" / "person_01"
    data_root.mkdir(parents=True)
    (data_root / "a.jpg").write_bytes(b"x")
    resolved, debug = _resolve_existing_external_dataset_dir(cfg, "UERC")
    assert resolved.name in {"UERC", "subjects"}
    assert debug["probe"]["num_images_recursive"] >= 1


def test_compute_pair_metrics_conditioned_by_side_same_side_easy_case():
    embs = torch.tensor([
        [1.0, 0.0],
        [0.98, 0.02],
        [0.0, 1.0],
        [0.02, 0.98],
    ], dtype=torch.float32)
    embs = torch.nn.functional.normalize(embs, p=2, dim=1)
    labels = np.array([0, 0, 1, 1])
    sides = ["left", "left", "left", "left"]
    metrics = compute_pair_metrics_conditioned_by_side(embs, labels, sides, condition="same_side", max_genuine_pairs=100, max_impostor_pairs=100, seed=7)
    assert metrics["status"] == "ok"
    assert metrics["eer"] < 0.10


def test_fuse_embedding_tensors_concat_shapes_and_normalizes():
    a = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    b = torch.tensor([[0.9, 0.1], [0.1, 0.9]], dtype=torch.float32)
    fused = fuse_embedding_tensors([a, b], weights=[1.0, 0.5], mode="concat")
    assert fused.shape == (2, 4)
    norms = torch.linalg.norm(fused, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_quality_gate_manifest_keeps_top_quality_images():
    manifest = {"id_a": ["a1.jpg", "a2.jpg", "a3.jpg", "a4.jpg"]}
    path_meta = {
        "a1.jpg": {"quality_score": 0.1},
        "a2.jpg": {"quality_score": 0.9},
        "a3.jpg": {"quality_score": 0.8},
        "a4.jpg": {"quality_score": 0.2},
    }
    gated = _quality_gate_manifest(manifest, path_meta, top_fraction=0.5, min_images_per_id=2, max_images_per_id=None)
    assert gated["id_a"] == ["a2.jpg", "a3.jpg"]


def test_resolve_models_finds_recursive_checkpoint_candidates(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import evaluation.external_benchmark as eb

    repo = tmp_path / "repo"
    ckpt_dir = repo / "outputs" / "earsynth_earvn" / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    stage2 = ckpt_dir / "earid_encoder.pth"
    stage7 = ckpt_dir / "verification_model.pth"
    stage2.write_bytes(b"x")
    stage7.write_bytes(b"y")

    monkeypatch.setattr(eb, "repo_root", lambda: repo)

    class DummyCfg:
        pass

    cfg = DummyCfg()
    cfg.external_benchmark = {"models": {}}
    dirs = SimpleNamespace(root=repo / "outputs" / "earsynth_earvn", checkpoints=repo / "outputs" / "earsynth_earvn" / "checkpoints", verification=repo / "outputs" / "earsynth_earvn" / "verification")
    dirs.verification.mkdir(parents=True, exist_ok=True)
    models = _resolve_models(cfg, dirs)
    assert models["identification_stage2"].endswith("earid_encoder.pth")
    assert models["verification_stage7"].endswith("verification_model.pth")


def test_resolve_models_uses_previous_benchmark_report(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import evaluation.external_benchmark as eb

    repo = tmp_path / "repo"
    stage2 = repo / "legacy" / "checkpoints" / "earid_encoder.pth"
    stage7 = repo / "legacy" / "checkpoints" / "verification_model.pth"
    stage2.parent.mkdir(parents=True)
    stage2.write_bytes(b"x")
    stage7.write_bytes(b"y")
    report = repo / "outputs" / "earsynth_earvn" / "external_benchmark" / "results" / "benchmark_report.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text('{"models": {"identification_stage2": "%s", "verification_stage7": "%s"}}' % (stage2, stage7))

    monkeypatch.setattr(eb, "repo_root", lambda: repo)

    class DummyCfg:
        pass

    cfg = DummyCfg()
    cfg.external_benchmark = {"models": {}}
    dirs = SimpleNamespace(root=repo / "new_outputs" / "earsynth_earvn", checkpoints=repo / "new_outputs" / "earsynth_earvn" / "checkpoints", verification=repo / "new_outputs" / "earsynth_earvn" / "verification")
    dirs.checkpoints.mkdir(parents=True, exist_ok=True)
    dirs.verification.mkdir(parents=True, exist_ok=True)
    models = _resolve_models(cfg, dirs)
    assert models["identification_stage2"] == str(stage2)
    assert models["verification_stage7"] == str(stage7)


def test_render_plots_creates_nested_output_dirs(tmp_path):
    from evaluation.external_benchmark import _render_plots

    rows = [
        {
            "status": "ok",
            "dataset": "DummySet",
            "model": "fusion_stage2_stage7",
            "verification": {
                "eer": 0.1,
                "tar_at_far_0_1": 0.5,
                "genuine_scores": [0.8, 0.9],
                "impostor_scores": [0.1, 0.2],
                "roc_curve": {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]},
                "side_conditioned": {},
            },
            "identification": {
                "rank1": 1.0,
                "cmc": [1.0, 1.0],
            },
        }
    ]
    out_dir = tmp_path / "plots" / "quality_gate"
    _render_plots(rows, out_dir)
    assert (out_dir / "fusion_stage2_stage7_roc_all_datasets.png").exists()
    assert (out_dir / "DummySet_model_roc_comparison.png").exists()


def test_build_gallery_probe_quality_top_prefers_best_images():
    manifest = {"id_a": ["a1.jpg", "a2.jpg", "a3.jpg"], "id_b": ["b1.jpg", "b2.jpg", "b3.jpg"]}
    meta = {
        "a1.jpg": {"quality_score": 0.1}, "a2.jpg": {"quality_score": 0.9}, "a3.jpg": {"quality_score": 0.8},
        "b1.jpg": {"quality_score": 0.2}, "b2.jpg": {"quality_score": 0.95}, "b3.jpg": {"quality_score": 0.85},
    }
    split = build_gallery_probe(manifest, gallery_images_per_id=1, probe_images_per_id=1, seed=7, path_meta=meta, gallery_selection="quality_top", probe_selection="quality_next")
    assert str(split["gallery_paths"][0]).endswith("a2.jpg")
    assert str(split["gallery_paths"][1]).endswith("b2.jpg")


def test_compute_template_verification_metrics_easy_case():
    manifest = {"id_a": ["a1.jpg", "a2.jpg", "a3.jpg"], "id_b": ["b1.jpg", "b2.jpg", "b3.jpg"]}
    all_paths = [Path("a1.jpg"), Path("a2.jpg"), Path("a3.jpg"), Path("b1.jpg"), Path("b2.jpg"), Path("b3.jpg")]
    embs = torch.tensor([
        [1.0, 0.0], [0.98, 0.02], [0.97, 0.03],
        [0.0, 1.0], [0.02, 0.98], [0.03, 0.97],
    ], dtype=torch.float32)
    embs = torch.nn.functional.normalize(embs, p=2, dim=1)
    metrics = compute_template_verification_metrics(
        manifest,
        all_paths,
        embs,
        gallery_images_per_id=1,
        probe_images_per_id=2,
        seed=3,
        path_meta=None,
        gallery_selection="random",
        probe_selection="random",
        max_impostor_pairs=100,
    )
    assert metrics["status"] == "ok"
    assert metrics["eer"] < 0.10


def test_compute_pair_metrics_sampled_sanitizes_nan_embeddings():
    embs = torch.tensor([
        [1.0, 0.0],
        [float('nan'), float('nan')],
        [0.0, 1.0],
        [0.0, 1.0],
    ], dtype=torch.float32)
    labels = np.array([0, 0, 1, 1])
    metrics = compute_pair_metrics_sampled(embs, labels, max_genuine_pairs=100, max_impostor_pairs=100, seed=11)
    assert metrics["status"] == "ok"
    assert np.isfinite(metrics["eer"])
    assert metrics["dropped_nonfinite_genuine_pairs"] >= 0


def test_fuse_embedding_tensors_sanitizes_nonfinite_inputs():
    a = torch.tensor([[1.0, 0.0], [float('nan'), float('nan')]], dtype=torch.float32)
    b = torch.tensor([[0.0, 1.0], [0.5, 0.5]], dtype=torch.float32)
    fused = fuse_embedding_tensors([a, b], weights=[1.0, 1.0], mode="concat")
    assert torch.isfinite(fused).all()
