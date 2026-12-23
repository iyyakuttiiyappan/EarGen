"""Balanced identity sampling and metric-learning losses."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Dict, Iterable, Iterator, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import BatchSampler


class BalancedIdentityBatchSampler(BatchSampler):
    """Sample P identities and K images per identity in each batch.

    Works well for metric learning losses such as batch-hard triplet.
    Sampling is done with replacement when an identity has fewer than K images.
    """

    def __init__(
        self,
        labels: Iterable[int],
        batch_size: int,
        samples_per_identity: int = 4,
        seed: int = 42,
        num_batches: int | None = None,
    ):
        labels = list(int(x) for x in labels)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if samples_per_identity <= 0:
            raise ValueError("samples_per_identity must be positive")
        if batch_size < samples_per_identity:
            raise ValueError("batch_size must be >= samples_per_identity")

        self.labels = labels
        self.batch_size = int(batch_size)
        self.samples_per_identity = int(samples_per_identity)
        self.identities_per_batch = max(1, self.batch_size // self.samples_per_identity)
        self.seed = int(seed)
        self.label_to_indices: Dict[int, List[int]] = defaultdict(list)
        for idx, label in enumerate(self.labels):
            self.label_to_indices[int(label)].append(int(idx))
        self.unique_labels = sorted(self.label_to_indices.keys())
        if not self.unique_labels:
            raise ValueError("BalancedIdentityBatchSampler received no labels")
        self.num_batches = int(num_batches) if num_batches is not None else max(1, math.ceil(len(self.labels) / self.batch_size))

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed)
        for batch_idx in range(self.num_batches):
            if len(self.unique_labels) >= self.identities_per_batch:
                batch_labels = rng.sample(self.unique_labels, self.identities_per_batch)
            else:
                batch_labels = [rng.choice(self.unique_labels) for _ in range(self.identities_per_batch)]

            batch: List[int] = []
            for label in batch_labels:
                indices = self.label_to_indices[label]
                if len(indices) >= self.samples_per_identity:
                    chosen = rng.sample(indices, self.samples_per_identity)
                else:
                    chosen = [rng.choice(indices) for _ in range(self.samples_per_identity)]
                batch.extend(chosen)

            if len(batch) < self.batch_size:
                extras = [rng.randrange(len(self.labels)) for _ in range(self.batch_size - len(batch))]
                batch.extend(extras)
            elif len(batch) > self.batch_size:
                rng.shuffle(batch)
                batch = batch[: self.batch_size]

            rng.shuffle(batch)
            yield batch
            rng.seed(self.seed + batch_idx + 1)


class BatchHardTripletLoss(nn.Module):
    """Batch-hard triplet loss operating on cosine similarity."""

    def __init__(self, margin: float = 0.2):
        super().__init__()
        self.margin = float(margin)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if embeddings.ndim != 2:
            raise ValueError("embeddings must be 2D")
        if labels.ndim != 1:
            raise ValueError("labels must be 1D")
        if embeddings.shape[0] != labels.shape[0]:
            raise ValueError("embeddings and labels must have matching batch size")
        if embeddings.shape[0] < 2:
            return embeddings.new_zeros(())

        embs = F.normalize(embeddings, p=2, dim=1)
        sim = embs @ embs.T
        device = embeddings.device
        labels = labels.view(-1)
        same = labels.unsqueeze(0) == labels.unsqueeze(1)
        eye = torch.eye(labels.shape[0], dtype=torch.bool, device=device)
        pos_mask = same & ~eye
        neg_mask = ~same

        if not bool(pos_mask.any()) or not bool(neg_mask.any()):
            return embeddings.new_zeros(())

        hardest_pos = sim.masked_fill(~pos_mask, 2.0).min(dim=1).values
        hardest_neg = sim.masked_fill(~neg_mask, -2.0).max(dim=1).values
        valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
        if not bool(valid.any()):
            return embeddings.new_zeros(())
        losses = F.relu(self.margin + hardest_neg[valid] - hardest_pos[valid])
        return losses.mean() if losses.numel() else embeddings.new_zeros(())
