import torch


def retrieval_metrics(query, labels, method, gallery=None, gallery_labels=None):
    """Exact blockwise rankings. Preserve the three historical AP definitions."""
    same = gallery is None
    if same:
        gallery, gallery_labels = query, labels
    ks = (1, 2, 4, 8) if same else (1, 10, 20, 40)
    count = len(gallery) - int(same)
    if count < 1 or len(query) == 0:
        raise ValueError("Empty query or no gallery candidates")
    totals = {f"R@{k}": 0 for k in ks}
    if same:
        totals["mAP"] = 0
    for start in range(0, len(query), 256):
        q = query[start:start + 256]
        scores = q @ gallery.T
        matches = labels[start:start + len(q), None] == gallery_labels[None, :]
        freq = matches.sum(1, keepdim=True)
        if same:
            scores[:, start:start + len(q)].fill_diagonal_(-torch.inf)
        depth = count if same else min(count, max(ks))
        if same and method not in ("contextual", "dgml"):
            depth = min(depth, 1000)
        indices = scores.topk(depth).indices
        hits = matches.gather(1, indices)
        for k in ks:
            totals[f"R@{k}"] += hits[:, :k].any(1).sum().item()
        if same:
            ranks = torch.arange(1, depth + 1, device=query.device)
            if method == "dgml":
                hits = hits & (ranks <= freq)
            denominator = freq - 1 if method == "contextual" else freq
            precision = hits.cumsum(1) / ranks
            totals["mAP"] += ((precision * hits).sum(1, keepdim=True)
                              / denominator.clamp_min(1)).sum().item()
    return {k: 100 * v / len(query) for k, v in totals.items()}
