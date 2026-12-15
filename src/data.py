"""Datasets driven by a fixed split file (splits.csv), plus the legacy random 80/20 split used for comparison."""
import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def build_transforms(aug: str = "basic"):
    """'basic' = resize, horizontal flip, rotation up to 10 degrees (used in the paper).
    'strong' adds vertical flip, random resized crop and mild colour jitter."""
    if aug == "basic":
        train = [transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(),
                 transforms.RandomRotation(10)]
    elif aug == "strong":
        train = [transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
                 transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                 transforms.RandomRotation(10),
                 transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)]
    else:
        raise ValueError(aug)
    norm = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return (transforms.Compose(train + norm),
            transforms.Compose([transforms.Resize((224, 224))] + norm))


class CSVImageDataset(Dataset):
    def __init__(self, df, root, transform):
        self.paths = [os.path.join(root, p) for p in df["path"]]
        self.labels = df["label_idx"].tolist()
        self.rel = df["path"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), self.labels[i]


def make_loaders(data_dir, split_csv=None, batch_size=8, workers=4, aug="basic", legacy=False):
    """Returns dict of DataLoaders ('train', 'val', and 'test' when available) and class names."""
    tr_tf, ev_tf = build_transforms(aug)
    if legacy:
        # Legacy random split: ImageFolder order + stratified 80/20, random_state=42.
        from sklearn.model_selection import train_test_split
        from torch.utils.data import Subset
        full_tr = datasets.ImageFolder(data_dir, transform=tr_tf)
        full_ev = datasets.ImageFolder(data_dir, transform=ev_tf)
        idx = list(range(len(full_tr)))
        tr_idx, va_idx = train_test_split(idx, test_size=0.2, stratify=full_tr.targets,
                                          random_state=42)
        sets = {"train": Subset(full_tr, tr_idx), "val": Subset(full_ev, va_idx)}
        classes = full_tr.classes
        names = {"val": [os.path.relpath(full_ev.imgs[i][0], data_dir) for i in va_idx]}
    else:
        df = pd.read_csv(split_csv)
        classes = sorted(df["label"].unique())
        df["label_idx"] = df["label"].map({c: i for i, c in enumerate(classes)})
        sets, names = {}, {}
        for s in ("train", "val", "test"):
            part = df[df["split"] == s].reset_index(drop=True)
            if len(part):
                sets[s] = CSVImageDataset(part, data_dir, tr_tf if s == "train" else ev_tf)
                names[s] = part["path"].tolist()
    loaders = {}
    for s, ds in sets.items():
        loaders[s] = DataLoader(ds, batch_size=batch_size, shuffle=(s == "train"),
                                num_workers=workers, pin_memory=torch.cuda.is_available(),
                                drop_last=False, persistent_workers=workers > 0)
    return loaders, classes, names


def class_counts(loader):
    ds = loader.dataset
    labels = ds.labels if hasattr(ds, "labels") else [ds.dataset.targets[i] for i in ds.indices]
    return torch.bincount(torch.tensor(labels))
