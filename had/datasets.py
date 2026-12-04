# Domain-incremental dataset loaders.
# Copyright 2022-present, Lorenzo Bonicelli, Pietro Buzzega, Matteo Boschini,
# Angelo Porrello, Simone Calderara. Rotation: Copyright 2020-present,
# Pietro Buzzega, Matteo Boschini, Angelo Porrello, Davide Abati, Simone Calderara.
# See LICENSE and THIRD_PARTY_NOTICES.md.
from argparse import Namespace
from pathlib import Path
from typing import List, Tuple
import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision.datasets import MNIST, ImageFolder
from torchvision.datasets.folder import default_loader
import torchvision.transforms as transforms
import torchvision.transforms.functional as F


class ContinualDataset:
    def __init__(self, args):
        self.train_loaders = []
        self.test_loaders = []
        self.i = 0
        self.args = args


class MyMNIST(MNIST):
    """
    Overrides the MNIST dataset to change the getitem function.
    """

    def __init__(
        self, root, train=True, transform=None, target_transform=None, download=False
    ) -> None:
        super(MyMNIST, self).__init__(root, train, transform, target_transform, download)

    def __getitem__(self, index: int):
        """
        Gets the requested element from the dataset.
        :param index: index of the element to be returned
        :returns: tuple: (image, target, index) where target is the id of the target class.
        """
        img, target = self.data[index], int(self.targets[index])

        # doing this so that it is consistent with all other datasets
        # to return a PIL Image
        img = Image.fromarray(img.numpy(), mode="L")

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target, index


class FixedRotation(object):
    """
    Defines a fixed rotation for a numpy array.
    """

    def __init__(self, seed: int, deg_min: int = 0, deg_max: int = 180) -> None:
        """
        Initializes the rotation with a random angle.
        :param seed: seed of the rotation
        :param deg_min: lower extreme of the possible random angle
        :param deg_max: upper extreme of the possible random angle
        """
        self.seed = seed
        self.deg_min = deg_min
        self.deg_max = deg_max

        np.random.seed(seed)
        self.degrees = np.random.uniform(self.deg_min, self.deg_max)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """
        Applies the rotation.
        :param x: image to be rotated
        :return: rotated image
        """
        return F.rotate(x, self.degrees)


class RotatedMNIST(ContinualDataset):
    NAME = "rot-mnist"
    N_CLASSES_PER_TASK = 10
    N_TASKS = 20
    INDIM = (1, 28, 28)
    MAX_N_SAMPLES_PER_TASK = 60000

    def __init__(self, args: Namespace, distill):
        super().__init__(args)
        self.setup_loaders()

    def setup_loaders(self):
        (self.test_loaders, self.train_loaders) = ([], [])
        step = 180 // self.N_TASKS
        rng = np.random
        angle_ranges = [(i * step, (i + 1) * step) for i in range(self.N_TASKS)]
        for lo, hi in angle_ranges:
            transform = transforms.Compose(
                [
                    FixedRotation(seed=int(rng.randint(9999)), deg_min=lo, deg_max=hi),
                    transforms.ToTensor(),
                ]
            )
            train_dataset = MyMNIST(
                os.path.join(self.args.data_root, "MNIST"),
                train=True,
                download=False,
                transform=transform,
            )
            test_dataset = MyMNIST(
                os.path.join(self.args.data_root, "MNIST"),
                train=False,
                download=False,
                transform=transform,
            )
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.args.batch_size,
                shuffle=True,
                num_workers=self.args.num_workers,
            )
            test_loader = DataLoader(
                test_dataset,
                batch_size=self.args.batch_size,
                shuffle=False,
                num_workers=self.args.num_workers,
            )
            self.test_loaders.append(test_loader)
            self.train_loaders.append(train_loader)


class Core50(ImageFolder):
    """
    Indexed ImageFolder for the 50 object instances in each CORe50 session.
    """

    def __init__(self, root, transform=None, target_transform=None):
        super(Core50, self).__init__(root, transform, target_transform)

    def find_classes(self, directory: str):
        classes, class_to_idx = super().find_classes(directory)

        exclude_folders = ["@eaDir", ".DS_Store"]
        classes_to_remove = [cls for cls in classes if cls in exclude_folders]

        for cls in classes_to_remove:
            classes.remove(cls)

        class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}

        return classes, class_to_idx

    def __getitem__(self, index: int):
        """
        Gets the requested element from the dataset.
        :param index: index of the element to be returned
        :returns: tuple: (image, target, index) where target is the id of the target class.
        """
        path, target = self.samples[index]
        img = self.loader(path)

        if self.transform is not None:
            img = self.transform(img)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return img, target, index


class SequentialCore50Small(ContinualDataset):
    NAME = "seq-core50-s"
    N_CLASSES_PER_TASK = 50
    N_TASKS = 11
    INDIM = (3, 32, 32)
    MAX_N_SAMPLES_PER_TASK = 16000

    def __init__(self, args: Namespace, distill):
        super().__init__(args)
        self.distill = distill
        self.args = args
        self.setup_loaders()

    def setup_loaders(self):
        (self.test_loaders, self.train_loaders) = ([], [])
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        _sz = getattr(self.args, "size", 32)
        resize = transforms.Resize((_sz, _sz))
        for i in range(self.N_TASKS):
            if self.distill:
                train_transform = transforms.Compose(
                    [resize, transforms.RandomHorizontalFlip(), transforms.ToTensor()]
                )
            else:
                train_transform = transforms.Compose(
                    [resize, transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize]
                )
            test_transform = transforms.Compose([resize, transforms.ToTensor(), normalize])
            trainset_full = Core50(
                os.path.join(self.args.data_root, "DIL", "core50_128x128", f"s{i + 1}"),
                transform=train_transform,
            )
            testset_full = Core50(
                os.path.join(self.args.data_root, "DIL", "core50_128x128", f"s{i + 1}"),
                transform=test_transform,
            )
            length = len(trainset_full)
            train_length = int(0.8 * length)
            test_length = length - train_length
            (train_dataset, _) = random_split(
                trainset_full,
                [train_length, test_length],
                generator=torch.Generator().manual_seed(3407),
            )
            (_, test_dataset) = random_split(
                testset_full,
                [train_length, test_length],
                generator=torch.Generator().manual_seed(3407),
            )
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.args.batch_size,
                shuffle=True,
                num_workers=self.args.num_workers,
            )
            test_loader = DataLoader(
                test_dataset,
                batch_size=self.args.batch_size,
                shuffle=False,
                num_workers=self.args.num_workers,
            )
            self.test_loaders.append(test_loader)
            self.train_loaders.append(train_loader)


PACS_CLASSES = ["dog", "elephant", "giraffe", "guitar", "horse", "house", "person"]
PACS_DOMAINS = ["photo", "art_painting", "cartoon", "sketch"]


def _build_class_to_idx(root_dir: str):
    present = set([d.name for d in Path(root_dir).iterdir() if d.is_dir()])
    if not set(PACS_CLASSES).issubset(present):
        pass
    return {c: i for i, c in enumerate(PACS_CLASSES)}


def _dataset_info(txt_file: str, domain_root: str, class_to_idx: dict):

    img_rel_list, labels = [], []
    with open(txt_file, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            rel = parts[0]
            if len(parts) >= 2:
                y = int(parts[1])
            else:
                cls_name = Path(rel).parts[0]
                y = class_to_idx[cls_name]
            img_rel_list.append(rel)
            labels.append(y - 1)

    # Resolve and validate image paths.
    img_abs_list = []
    for rel in img_rel_list:
        p = os.path.join(domain_root, rel)
        if not os.path.exists(p):
            raise FileNotFoundError(f"Can't find:  {p}")
        img_abs_list.append(p)
    return img_abs_list, labels


class PACS(Dataset):
    def __init__(self, items: List[Tuple[str, int]], transform=None, domain_label: int = 0):
        self.items = items
        self.transform = transform
        self.loader = default_loader
        self.domain_label = domain_label
        # Expose labels and paths for class sampling and split checks.
        self.targets = [y for _, y in items]
        self.paths = [p for p, _ in items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index: int):
        path, target = self.items[index]
        img = self.loader(path)
        if self.transform is not None:
            img = self.transform(img)
        return img, target, index


class SequentialPACS(ContinualDataset):
    NAME = "pacs"
    N_CLASSES_PER_TASK = 7
    N_TASKS = len(PACS_DOMAINS)
    INDIM = (3, 32, 32)
    MAX_N_SAMPLES_PER_TASK = 16000

    def __init__(
        self,
        args: Namespace,
        distill: bool = False,
        size: int = 32,
        txt_dir: str = None,
        domains: List[str] = None,
    ):
        super().__init__(args)
        self.distill = distill
        self.size = size
        self.txt_dir = os.path.join(args.data_root, "PACS", "texts")
        self.domains = domains if domains is not None else PACS_DOMAINS
        self.N_TASKS = len(self.domains)
        self.INDIM = (3, size, size)
        self.setup_loaders()

    def _build_transforms(self):
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        tr = [
            transforms.Resize((self.size, self.size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
        te = [transforms.Resize((self.size, self.size)), transforms.ToTensor()]
        if not self.distill:
            tr.append(normalize)
            te.append(normalize)
        return (transforms.Compose(tr), transforms.Compose(te))

    def _read_split(self, domain: str, domain_label: int):
        domain_root = os.path.join(self.args.data_root, "PACS", "images")
        class_to_idx = _build_class_to_idx(domain_root)
        train_txt = os.path.join(self.txt_dir, f"{domain}_train_kfold.txt")
        crossval_txt = os.path.join(self.txt_dir, f"{domain}_crossval_kfold.txt")
        (tr_names, tr_labels) = _dataset_info(train_txt, domain_root, class_to_idx)
        (te_names, te_labels) = _dataset_info(crossval_txt, domain_root, class_to_idx)
        train_domain_labels = [domain_label] * len(tr_labels)
        test_domain_labels = [domain_label] * len(te_labels)
        return (tr_names, tr_labels, train_domain_labels, te_names, te_labels, test_domain_labels)

    def setup_loaders(self):
        (self.test_loaders, self.train_loaders) = ([], [])
        (train_tf, test_tf) = self._build_transforms()
        for d_idx, domain in enumerate(self.domains):
            (tr_names, tr_labels, tr_dlabels, te_names, te_labels, te_dlabels) = self._read_split(
                domain, d_idx
            )
            tr_items = list(zip(tr_names, tr_labels))
            te_items = list(zip(te_names, te_labels))
            tr_ds = PACS(tr_items, transform=train_tf, domain_label=d_idx)
            te_ds = PACS(te_items, transform=test_tf, domain_label=d_idx)
            tr_loader = DataLoader(
                tr_ds,
                batch_size=self.args.batch_size,
                shuffle=True,
                num_workers=self.args.num_workers,
                pin_memory=True,
            )
            te_loader = DataLoader(
                te_ds,
                batch_size=self.args.batch_size,
                shuffle=False,
                num_workers=self.args.num_workers,
                pin_memory=True,
            )
            tr_ds.targets_domain = tr_dlabels
            te_ds.targets_domain = te_dlabels
            self.train_loaders.append(tr_loader)
            self.test_loaders.append(te_loader)


def build_stream(args):
    constructors = {
        "rot-mnist": RotatedMNIST,
        "seq-core50-s": SequentialCore50Small,
        "pacs": SequentialPACS,
    }
    return constructors[args.dataset](args, distill=True)


def check_data(args):
    """Check the local layout without downloads, image augmentation or training."""
    root = Path(args.data_root)
    report = {"dataset": args.dataset_name, "data_root": str(root)}
    if args.dataset == "rot-mnist":
        raw = root / "MNIST" / "MyMNIST" / "raw"
        files = [
            "train-images-idx3-ubyte",
            "train-labels-idx1-ubyte",
            "t10k-images-idx3-ubyte",
            "t10k-labels-idx1-ubyte",
        ]
        for name in files:
            if not (raw / name).is_file():
                raise FileNotFoundError(
                    f"Missing {raw / name}. See the MNIST download instructions in README.md."
                )
        report.update(domains=20, required_files=len(files))
    elif args.dataset == "seq-core50-s":
        expected = {f"o{i}" for i in range(1, 51)}
        for session in range(1, 12):
            directory = root / "DIL" / "core50_128x128" / f"s{session}"
            if not directory.is_dir():
                raise FileNotFoundError(
                    f"Missing {directory}. Download the cropped CORe50 image archive."
                )
            present = {
                p.name
                for p in directory.iterdir()
                if p.is_dir() and p.name not in ("@eaDir", ".DS_Store")
            }
            if present != expected:
                raise ValueError(f"{directory} must contain exactly o1 through o50.")
            for name in sorted(expected):
                if not any(
                    p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")
                    for p in (directory / name).rglob("*")
                    if p.is_file()
                ):
                    raise FileNotFoundError(f"No images in {directory / name}")
        report.update(domains=11, classes=50, split_seed=3407)
    else:
        counts = {}
        for domain in PACS_DOMAINS:
            sets = []
            for split in ("train", "crossval"):
                path = root / "PACS" / "texts" / f"{domain}_{split}_kfold.txt"
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Missing {path}. Download the official PACS split files."
                    )
                items = set()
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip() or line.lstrip().startswith("#"):
                        continue
                    parts = line.split()
                    if len(parts) != 2 or not 1 <= int(parts[1]) <= 7:
                        raise ValueError(f"{path}: expected relative/path.jpg and label 1..7.")
                    image = root / "PACS" / "images" / parts[0]
                    if not image.is_file():
                        raise FileNotFoundError(image)
                    items.add(parts[0])
                if not items:
                    raise ValueError(f"Empty split: {path}")
                counts[f"{domain}_{split}"] = len(items)
                sets.append(items)
            if sets[0] & sets[1]:
                raise ValueError(
                    f"Train/crossval overlap in {domain}. Use the original split files."
                )
        report.update(domains=4, samples=counts)
    return report
