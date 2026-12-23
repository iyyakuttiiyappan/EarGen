import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.external_benchmark import _apply_protocol_preset
from utils.config import ConfigNode


def test_apply_protocol_preset_single_shot_sets_gallery_probe_and_disables_template():
    cfg = ConfigNode({
        "external_benchmark": ConfigNode({
            "protocol_preset": "single_shot_strict",
            "quality_gate": ConfigNode({"enabled": True}),
        })
    })
    info = _apply_protocol_preset(cfg)
    ext = cfg.external_benchmark
    assert info["name"] == "single_shot_strict"
    assert ext.gallery_images_per_id == 1
    assert ext.probe_images_per_id == 1
    assert ext.template_verification_enabled is False
    assert ext.quality_gate.enabled is False


def test_apply_protocol_preset_template_quality_enables_template_verification():
    cfg = ConfigNode({
        "external_benchmark": ConfigNode({
            "protocol_preset": "template_quality",
            "quality_gate": ConfigNode({"enabled": False}),
        })
    })
    info = _apply_protocol_preset(cfg)
    ext = cfg.external_benchmark
    assert info["name"] == "template_quality"
    assert ext.gallery_selection == "quality_top"
    assert ext.probe_selection == "quality_next"
    assert ext.template_verification_enabled is True
    assert ext.quality_gate.enabled is True
