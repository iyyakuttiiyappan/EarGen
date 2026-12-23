import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.visualize import plot_hist, plot_score_histogram


def test_plot_hist_accepts_numpy_bins_array(tmp_path: Path):
    out = tmp_path / 'hist.png'
    values = np.array([0.1, 0.2, 0.3, 0.4], dtype=float)
    bins = np.linspace(0.0, 1.0, 5)
    plot_hist(values, out, title='Histogram', xlabel='x', bins=bins)
    assert out.exists()
    assert out.stat().st_size > 0


def test_plot_hist_skips_empty_numpy_array(tmp_path: Path):
    out = tmp_path / 'empty_hist.png'
    plot_hist(np.array([], dtype=float), out, title='Empty', xlabel='x', bins=np.linspace(0.0, 1.0, 5))
    assert not out.exists()


def test_plot_score_histogram_accepts_numpy_arrays(tmp_path: Path):
    out = tmp_path / 'scores.png'
    genuine = np.array([0.6, 0.7, 0.8], dtype=float)
    impostor = np.array([0.1, 0.2, 0.3], dtype=float)
    plot_score_histogram(genuine, impostor, out, title='Scores')
    assert out.exists()
    assert out.stat().st_size > 0
