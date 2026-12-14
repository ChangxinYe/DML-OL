"""Balanced four-image class draws used by the Contextual experiments."""
import numpy as np


class BalancedBatches:
    def __init__(self, samples, batch_size, *, inshop=False):
        grouped = {}
        for i, (_, label) in enumerate(samples):
            grouped.setdefault(label, []).append(i)
        self.groups = list(grouped.values())
        self.draws = batch_size // 4
        if batch_size % 4 or not 2 <= self.draws <= len(grouped) or batch_size > len(samples):
            raise ValueError("Contextual needs a multiple of 4 with at least two distinct classes")
        if not inshop and min(map(len, self.groups)) < 4:
            raise ValueError("Contextual requires four images per CUB or Cars class")
        self.inshop = inshop
        # The original sampler generates blocks of 96 classes before batching.
        self.block = 96 if len(grouped) >= 96 and 96 % self.draws == 0 else self.draws
        per_block = self.block // self.draws
        self.blocks = (len(samples) // batch_size + per_block - 1) // per_block

    def __len__(self):
        return self.blocks * (self.block // self.draws)

    def __iter__(self):
        remaining = [group.copy() for group in self.groups]
        for _ in range(self.blocks):
            classes = np.random.choice(len(self.groups), self.block, replace=False)
            batch = []
            for cls in classes:
                if len(remaining[cls]) < 4:
                    remaining[cls] = self.groups[cls].copy()
                picks = np.random.choice(remaining[cls], 4, replace=self.inshop)
                batch.extend(np.random.permutation(picks).tolist())
                for index in set(picks):
                    remaining[cls].remove(index)
                if len(batch) == 4 * self.draws:
                    yield batch
                    batch = []
