from pathlib import Path
import random

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def test_samples(root, dataset, legacy_cars=False):
    """Return a single self-retrieval split or disjoint query and gallery splits."""
    return _splits(root, dataset, legacy_cars=legacy_cars)


def train_samples(root, dataset, *, legacy_cars=False):
    samples = _splits(root, dataset, training=True, legacy_cars=legacy_cars)["train"]
    labels = sorted({label for _, label in samples})
    mapping = {label: i for i, label in enumerate(labels)}
    return [(path, mapping[label]) for path, label in samples]


def _splits(root, dataset, *, training=False, legacy_cars=False):
    root = Path(root)
    name = "train" if training else "test"
    if dataset == "cub":
        base = root / "cub200"
        if (base / "CUB_200_2011").is_dir():
            base /= "CUB_200_2011"
        labels = dict(line.split() for line in (base / "image_class_labels.txt").read_text().splitlines())
        pairs = (line.split() for line in (base / "images.txt").read_text().splitlines())
        return {name: [(base / "images" / p, int(labels[i])) for i, p in pairs
                       if (int(labels[i]) <= 100) == training]}
    if dataset == "cars":
        from scipy.io import loadmat

        base = root / "cars"
        annotations = loadmat(base / "cars_annos.mat", simplify_cells=True)["annotations"]
        split = 101 if legacy_cars else 98
        return {name: [(base / a["relative_im_path"], int(a["class"])) for a in annotations
                       if (a["class"] <= split) == training]}
    if dataset != "inshop":
        raise ValueError(dataset)
    base = root / "Inshop_Clothes"
    images = base / "Img" if (base / "Img/img").is_dir() else base
    splits = {"train": []} if training else {"query": [], "gallery": []}
    rows = (base / "Eval/list_eval_partition.txt").read_text().splitlines()[2:]
    for row in rows:
        path, item, split = row.split()
        if split in splits:
            splits[split].append((images / path, int(item.removeprefix("id_"))))
    return splits


class Images(Dataset):
    def __init__(self, samples, *, training=False, min_scale=0.08):
        self.samples = samples
        spatial = ([transforms.RandomResizedCrop(224, scale=(min_scale, 1.0)),
                    transforms.RandomHorizontalFlip()]
                   if training else [transforms.Resize(256), transforms.CenterCrop(224)])
        self.transform = transforms.Compose([
            *spatial, transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label


class ClassPairs:
    """Draw classes and two images per class with replacement, as in class_random."""

    def __init__(self, samples, batch_size):
        groups = {}
        for i, (_, label) in enumerate(samples):
            groups.setdefault(label, []).append(i)
        if len(groups) < 2 or batch_size < 4 or batch_size % 2 or batch_size > len(samples):
            raise ValueError("Need two classes and an even batch of 4 to dataset size")
        self.groups = list(groups.values())
        self.batch_size = batch_size
        self.batches = len(samples) // batch_size

    def __len__(self):
        return self.batches

    def __iter__(self):
        for _ in range(len(self)):
            groups = [random.choice(self.groups) for _ in range(self.batch_size // 2)]
            # A single-class batch has no valid negatives.
            while all(group is groups[0] for group in groups):
                groups[-1] = random.choice(self.groups)
            yield [random.choice(group) for group in groups for _ in range(2)]
