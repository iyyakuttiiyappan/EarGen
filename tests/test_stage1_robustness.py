import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))


class Node(dict):
    def __getattr__(self, item):
        return self[item]


def test_make_closed_set_split_keeps_train_and_holdout_for_two_ids():
    from data.prepare import make_closed_set_split

    identities = {
        "EarVN1__001": [Path(f"a_{i}.jpg") for i in range(5)],
        "EarVN1__002": [Path(f"b_{i}.jpg") for i in range(5)],
    }
    train, holdout, stats = make_closed_set_split(identities, train_fraction=0.8, min_images=3, max_images=None, seed=1)
    assert len(train) == 1
    assert len(holdout) == 1
    assert stats["train_identities"] == 1
    assert stats["holdout_identities"] == 1


def test_load_selected_datasets_reads_nested_identity_folders(tmp_path: Path):
    from data.prepare import load_selected_datasets

    data_root = tmp_path / "data"
    nested = data_root / "EarVN1.0" / "images"
    pdir = nested / "001"
    pdir.mkdir(parents=True)
    for i in range(5):
        Image.fromarray(np.full((16, 16, 3), i, dtype=np.uint8)).save(pdir / f"img_{i}.jpg")

    cfg = Node(
        paths=Node(data_root=str(data_root), datasets=Node(EarVN1="EarVN1.0"), output_root=str(tmp_path / "outputs")),
        data=Node(
            active_datasets=["EarVN1"],
            discovery=Node(ignore_dirnames=[], strategy="auto", filename_id_regex=None),
            dataset_profiles=Node(EarVN1=Node(strategy="auto", filename_id_regex=None)),
        ),
    )

    identities, inventory = load_selected_datasets(cfg)

    assert len(identities) == 1
    summary = inventory["EarVN1"]
    assert summary["num_images"] == 5
    assert summary["requested_dataset_root"].endswith(str(Path("data") / "EarVN1.0"))
