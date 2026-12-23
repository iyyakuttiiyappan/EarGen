#!/usr/bin/env python
from __future__ import annotations

import importlib
import json
import sys


def version_of(module_name: str):
    try:
        mod = importlib.import_module(module_name)
        return getattr(mod, '__version__', 'unknown')
    except Exception as exc:
        return f'MISSING ({exc})'


def main():
    report = {
        'python': sys.version.split()[0],
        'torch': version_of('torch'),
        'torchvision': version_of('torchvision'),
        'numpy': version_of('numpy'),
        'scipy': version_of('scipy'),
        'sklearn': version_of('sklearn'),
        'timm': version_of('timm'),
    }
    print(json.dumps(report, indent=2))
    numpy_ver = report['numpy']
    if isinstance(numpy_ver, str) and not numpy_ver.startswith('MISSING'):
        major = int(str(numpy_ver).split('.')[0])
        if major >= 2:
            print('\nWARNING: NumPy 2.x detected. If you see torch/scipy bridge warnings, use a clean env and reinstall from requirements.txt.')
    if str(report['timm']).startswith('MISSING'):
        print('INFO: timm is missing; the patched bundle will fall back to torchvision/simple_cnn backbones.')
    if str(report['sklearn']).startswith('MISSING') or str(report['scipy']).startswith('MISSING'):
        print('INFO: sklearn/scipy is missing; the patched bundle will use fallback ROC/MIA/embedding-plot code paths where possible.')


if __name__ == '__main__':
    main()
