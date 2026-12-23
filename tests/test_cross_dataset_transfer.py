from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from utils.config import ConfigNode


SCRIPT_PATH = REPO_ROOT / 'scripts' / '21_cross_dataset_transfer.py'
spec = importlib.util.spec_from_file_location('cross_dataset_transfer_script', SCRIPT_PATH)
mod = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(mod)


def _make_cfg(tmp_path: Path) -> ConfigNode:
    cfg = ConfigNode()
    cfg.paths = ConfigNode({
        'data_root': str(tmp_path / 'data'),
        'datasets': ConfigNode({'AMI': 'AMI', 'EarVN1': 'EarVN1.0'}),
        'output_root': str(tmp_path / 'outputs' / 'run'),
    })
    cfg.data = ConfigNode({'active_datasets': ['AMI']})
    cfg.external_benchmark = ConfigNode({'data_root': str(tmp_path / 'data' / 'test_data')})
    return cfg


def test_choose_source_dataset_dir_prefers_training_root(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    train_dir = tmp_path / 'data' / 'AMI' / '000'
    train_dir.mkdir(parents=True, exist_ok=True)
    (train_dir / 'img1.jpg').touch()

    selected, debug = mod._choose_source_dataset_dir(cfg, 'AMI')
    assert selected is not None
    assert selected == (tmp_path / 'data' / 'AMI').resolve()
    assert debug['selected']['source'] == 'paths.data_root'


def test_choose_source_dataset_dir_falls_back_to_external_root(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    ext_dir = tmp_path / 'data' / 'test_data' / 'AMI' / '000'
    ext_dir.mkdir(parents=True, exist_ok=True)
    (ext_dir / 'img1.jpg').touch()

    selected, debug = mod._choose_source_dataset_dir(cfg, 'AMI')
    assert selected is not None
    assert selected == (tmp_path / 'data' / 'test_data' / 'AMI').resolve()
    assert debug['selected']['source'] == 'external_benchmark'


def test_benchmark_source_training_defaults_to_fp32(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    mod._cfg_set(cfg, 'encoder', ConfigNode({'fp16': True}))
    encoder_cfg = mod._ensure_section(cfg, 'encoder')
    mod._cfg_set(encoder_cfg, 'fp16', False)
    assert bool(mod._cfg_get(encoder_cfg, 'fp16', True)) is False
