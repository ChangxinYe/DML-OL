from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def test_samples(root, dataset, legacy_cars=False):
    """Return a single self-retrieval split or disjoint query and gallery splits."""
    root = Path(root)
    if dataset == "cub":
        base = root / "cub200"
        if (base / "CUB_200_2011").is_dir():
            base /= "CUB_200_2011"
        labels = dict(line.split() for line in (base / "image_class_labels.txt").read_text().splitlines())
        pairs = (line.split() for line in (base / "images.txt").read_text().splitlines())
        return {"test": [(base / "images" / p, int(labels[i])) for i, p in pairs
                         if int(labels[i]) > 100]}
    if dataset == "cars":
        from scipy.io import loadmat

        base = root / "cars"
        annotations = loadmat(base / "cars_annos.mat", simplify_cells=True)["annotations"]
        split = 101 if legacy_cars else 98
        return {"test": [(base / a["relative_im_path"], int(a["class"])) for a in annotations
                         if a["class"] > split]}
    if dataset != "inshop":
        raise ValueError(dataset)
    base = root / "Inshop_Clothes"
    images = base / "Img" if (base / "Img/img").is_dir() else base
    splits = {"query": [], "gallery": []}
    rows = (base / "Eval/list_eval_partition.txt").read_text().splitlines()[2:]
    for row in rows:
        path, item, split = row.split()
        if split in splits:
            splits[split].append((images / path, int(item.removeprefix("id_"))))
    return splits


class Images(Dataset):
    def __init__(self, samples):
        self.samples = samples
        self.transform = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label
