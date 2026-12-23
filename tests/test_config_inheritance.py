from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

import utils.config as config_mod


def test_recursive_yaml_inheritance_without_omegaconf(monkeypatch, tmp_path):
    base = tmp_path / "base.yaml"
    mid = tmp_path / "mid.yaml"
    top = tmp_path / "top.yaml"
    base.write_text("""paths:
  data_root: ./data
  datasets:
    EarVN1: EarVN1.0
    UERC: UERC
""")
    mid.write_text("""inherit_from: "base.yaml"
paths:
  output_root: ./outputs/mid
""")
    top.write_text("""inherit_from: "mid.yaml"
paths:
  output_root: ./outputs/top
""")
    monkeypatch.setattr(config_mod, "OmegaConf", None)
    cfg = config_mod.load_config(top)
    assert cfg.paths.data_root == "./data"
    assert cfg.paths.datasets.EarVN1 == "EarVN1.0"
    assert cfg.paths.output_root == "./outputs/top"
