from math import ceil
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision import transforms
from .data import (
    TensorDataset,
    MultiEpochsDataLoader,
    MEANS,
    STDS,
    transform_mnist,
    transform_core50s,
    transform_pacs,
)
from .augment import DiffAug
from .utils import Normalize


class Synthesizer:
    """Condensed data class"""

    def __init__(self, args, nclass, nchannel, hs, ws, device="cuda"):
        self.ipc = args.ipc
        self.nclass = nclass
        self.nchannel = nchannel
        self.size = (hs, ws)
        self.device = device
        self.data = torch.randn(
            size=(self.nclass * self.ipc, self.nchannel, hs, ws),
            dtype=torch.float,
            requires_grad=True,
            device=self.device,
        )
        self.data.data = torch.clamp(self.data.data / 4 + 0.5, min=0.0, max=1.0)
        self.targets = torch.tensor(
            [np.ones(self.ipc) * i for i in range(nclass)],
            dtype=torch.long,
            requires_grad=False,
            device=self.device,
        ).view(-1)
        self.cls_idx = [[] for _ in range(self.nclass)]
        for i in range(self.data.shape[0]):
            self.cls_idx[self.targets[i]].append(i)
        print("\nDefine synthetic data: ", self.data.shape)
        self.factor = max(1, args.factor)
        self.decode_type = args.decode_type
        self.resize = nn.Upsample(size=self.size, mode="bilinear")
        print(f"Factor: {self.factor} ({self.decode_type})")

    def init(self, loader, init_type="mix"):
        """Initialize from tiles of current-domain real images."""
        print("Mixed initialize synset")
        for c in range(self.nclass):
            (img, _) = loader.class_sample(c, self.ipc * self.factor**2)
            img = img.data.to(self.device)
            s = self.size[0] // self.factor
            remained = self.size[0] % self.factor
            k = 0
            n = self.ipc
            h_loc = 0
            for i in range(self.factor):
                h_r = s + 1 if i < remained else s
                w_loc = 0
                for j in range(self.factor):
                    w_r = s + 1 if j < remained else s
                    img_part = F.interpolate(img[k * n : (k + 1) * n], size=(h_r, w_r))
                    self.data.data[
                        n * c : n * (c + 1), :, h_loc : h_loc + h_r, w_loc : w_loc + w_r
                    ] = img_part
                    w_loc += w_r
                    k += 1
                h_loc += h_r

    def parameters(self):
        parameter_list = [self.data]
        return parameter_list

    def subsample(self, data, target, max_size=-1):
        if data.shape[0] > max_size and max_size > 0:
            idx = torch.randperm(data.shape[0], device=data.device)[:max_size]
            data = data[idx]
            target = target[idx]
        return (data, target)

    def decode_zoom(self, img, target, factor):
        """Uniform multi-formation"""
        h = img.shape[-1]
        remained = h % factor
        if remained > 0:
            img = F.pad(img, pad=(0, factor - remained, 0, factor - remained), value=0.5)
        s_crop = ceil(h / factor)
        n_crop = factor**2
        cropped = []
        for i in range(factor):
            for j in range(factor):
                h_loc = i * s_crop
                w_loc = j * s_crop
                cropped.append(img[:, :, h_loc : h_loc + s_crop, w_loc : w_loc + s_crop])
        cropped = torch.cat(cropped)
        data_dec = self.resize(cropped)
        target_dec = torch.cat([target for _ in range(n_crop)])
        return (data_dec, target_dec)

    def decode(self, data, target, bound=128):
        if self.factor > 1:
            (data, target) = self.decode_zoom(data, target, self.factor)
        return (data, target)

    def sample(self, c, max_size=128):
        """Sample synthetic data per class"""
        idx_from = self.ipc * c
        idx_to = self.ipc * (c + 1)
        data = self.data[idx_from:idx_to]
        target = self.targets[idx_from:idx_to]
        (data, target) = self.decode(data, target, bound=max_size)
        (data, target) = self.subsample(data, target, max_size=max_size)
        self.data_dec = data
        self.target_dec = target
        return (self.data_dec, self.target_dec)

    def loader(self, args, augment=True, verbose=True):
        if args.dataset == "rot-mnist":
            (train_transform, _) = transform_mnist(
                augment=augment, from_tensor=True, normalize=False
            )
        elif args.dataset == "seq-core50-s":
            (train_transform, _) = transform_core50s(augment=augment, from_tensor=True)
        elif args.dataset == "pacs":
            (train_transform, _) = transform_pacs(augment=augment, from_tensor=True)
        else:
            raise ValueError(args.dataset)
        data_dec = []
        target_dec = []
        for c in range(self.nclass):
            data = self.data[self.targets == c].detach()
            target = self.targets[self.targets == c].detach()
            (data, target) = self.decode(data, target)
            data_dec.append(data)
            target_dec.append(target)
        data_dec = torch.cat(data_dec)
        target_dec = torch.cat(target_dec)
        data_dec = data_dec.cpu()
        target_dec = target_dec.cpu()
        if verbose:
            print("Decode condensed data", data_dec.shape)
        train_dataset = TensorDataset(data_dec, target_dec, train_transform)
        nw = 0
        train_loader = MultiEpochsDataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=nw,
            pin_memory=True,
            persistent_workers=nw > 0,
        )
        return train_loader


def diffaug(args, device="cuda"):
    """Differentiable augmentation for condensation"""
    aug_type = args.aug_type
    normalize = Normalize(mean=MEANS[args.dataset], std=STDS[args.dataset], device=device)
    print("Augmentation matching: ", aug_type)
    augment = DiffAug(strategy=aug_type, batch=True)
    aug_batch = transforms.Compose([normalize, augment])

    return aug_batch
