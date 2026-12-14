"""Image-level splits and synthetic crops for the CRNN reconstruction experiment."""
from itertools import product

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision import transforms


# In the original generator the two offsets are paired, not a Cartesian product.
BOXES = [(p, p, w, h) for p, w, h in product((5, 10, 15), (100, 150), (100, 150))]


def image_paths(root, dataset):
    if dataset == "cars":
        from scipy.io import loadmat

        base = root / "cars"
        rows = loadmat(base / "cars_annos.mat", simplify_cells=True)["annotations"]
        return [base / row["relative_im_path"] for row in rows]
    base = root / "cub200"
    if (base / "CUB_200_2011").is_dir():
        base /= "CUB_200_2011"
    rows = (base / "images.txt").read_text().splitlines()
    return sorted(base / "images" / row.split()[1] for row in rows)


def split_paths(paths, percent, seed):
    order = np.random.RandomState(seed).permutation(len(paths))
    boundary = len(paths) * percent // 100
    return ([paths[i] for i in order[:boundary]], [paths[i] for i in order[boundary:]])


class ReconstructionImages(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def crop_batch(images):
    # Reuse the same sampling grid for RGB; compute per-channel metrics afterwards.
    boxes = images.new_tensor(BOXES).repeat(len(images), 1)
    targets = [F.interpolate(images[:, :, y:y+h, x:x+w], size=(224, 224),
                             mode="bilinear", align_corners=False, antialias=True)
               for x, y, w, h in BOXES]
    return (images.repeat_interleave(len(BOXES), dim=0), boxes,
            torch.stack(targets, dim=1).flatten(0, 1))
