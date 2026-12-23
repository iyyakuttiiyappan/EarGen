from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn

from models.encoder import ArcFaceLoss
from utils.checkpoint import load_checkpoint_if_exists, save_checkpoint


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Identity()
        self.proj = nn.Linear(4, 4)

    def forward(self, x):
        return self.proj(x)


def test_resume_skips_arcface_with_class_count_mismatch(tmp_path):
    ckpt_path = tmp_path / "encoder_ckpt.pth"

    old_encoder = TinyEncoder()
    old_arcface = ArcFaceLoss(embedding_dim=4, num_classes=8)
    optimizer = torch.optim.SGD(list(old_encoder.parameters()) + list(old_arcface.parameters()), lr=0.1)

    with torch.no_grad():
        old_encoder.proj.weight.fill_(0.25)
        old_encoder.proj.bias.fill_(0.5)
        old_arcface.weight.fill_(0.75)

    save_checkpoint(ckpt_path, encoder=old_encoder, arcface=old_arcface, optimizer=optimizer, epoch=6)

    new_encoder = TinyEncoder()
    new_arcface = ArcFaceLoss(embedding_dim=4, num_classes=5)
    new_optimizer = torch.optim.SGD(list(new_encoder.parameters()) + list(new_arcface.parameters()), lr=0.1)

    initial_arcface = new_arcface.weight.detach().clone()
    start_epoch = load_checkpoint_if_exists(
        ckpt_path,
        encoder=new_encoder,
        arcface=new_arcface,
        optimizer=new_optimizer,
        device="cpu",
    )

    assert start_epoch == 0
    assert torch.allclose(new_encoder.proj.weight, old_encoder.proj.weight)
    assert torch.allclose(new_encoder.proj.bias, old_encoder.proj.bias)
    assert torch.allclose(new_arcface.weight, initial_arcface)
    assert new_arcface.weight.shape[0] == 5


def test_resume_full_checkpoint_keeps_epoch(tmp_path):
    ckpt_path = tmp_path / "encoder_ckpt_full.pth"

    encoder = TinyEncoder()
    arcface = ArcFaceLoss(embedding_dim=4, num_classes=5)
    optimizer = torch.optim.SGD(list(encoder.parameters()) + list(arcface.parameters()), lr=0.1)

    save_checkpoint(ckpt_path, encoder=encoder, arcface=arcface, optimizer=optimizer, epoch=3)

    new_encoder = TinyEncoder()
    new_arcface = ArcFaceLoss(embedding_dim=4, num_classes=5)
    new_optimizer = torch.optim.SGD(list(new_encoder.parameters()) + list(new_arcface.parameters()), lr=0.1)

    start_epoch = load_checkpoint_if_exists(
        ckpt_path,
        encoder=new_encoder,
        arcface=new_arcface,
        optimizer=new_optimizer,
        device="cpu",
    )

    assert start_epoch == 4
