import torch
import torchvision.transforms as transforms


MEANS = {
    "rot-mnist": [0.1307],
    "mnist": [0.1307],
    "pacs": [0.485, 0.456, 0.406],
    "seq-core50": [0.485, 0.456, 0.406],
    "seq-core50-s": [0.485, 0.456, 0.406],
}
STDS = {
    "rot-mnist": [0.3081],
    "mnist": [0.3081],
    "pacs": [0.229, 0.224, 0.225],
    "seq-core50": [0.229, 0.224, 0.225],
    "seq-core50-s": [0.229, 0.224, 0.225],
}


class TensorDataset(torch.utils.data.Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images  # CPU tensors
        self.targets = labels  # CPU tensors
        self.transform = transform

    def __getitem__(self, index):
        sample = self.images[index]
        if self.transform is not None:
            sample = self.transform(sample)
        target = self.targets[index]
        return sample, target

    def __len__(self):
        return self.images.shape[0]


def transform_pacs(augment=False, from_tensor=False, normalize=True):
    if not augment:
        aug = []
    else:
        aug = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
        print("Dataset with basic PACS augmentation")

    if from_tensor:
        cast = []
    else:
        cast = [transforms.ToTensor()]

    if normalize:
        normal_fn = [transforms.Normalize(mean=MEANS["pacs"], std=STDS["pacs"])]
    else:
        normal_fn = []

    train_transform = transforms.Compose(cast + aug + normal_fn)
    test_transform = transforms.Compose(cast + normal_fn)

    return train_transform, test_transform


def transform_core50s(augment=False, from_tensor=False, normalize=True):
    if not augment:
        aug = []
    else:
        aug = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
        print("Dataset with basic CORe50-S augmentation")

    if from_tensor:
        cast = []
    else:
        cast = [transforms.ToTensor()]

    if normalize:
        normal_fn = [transforms.Normalize(mean=MEANS["seq-core50"], std=STDS["seq-core50"])]
    else:
        normal_fn = []

    train_transform = transforms.Compose(cast + aug + normal_fn)
    test_transform = transforms.Compose(cast + normal_fn)

    return train_transform, test_transform


def transform_mnist(augment=False, from_tensor=False, normalize=True):
    if not augment:
        aug = []
    else:
        aug = [transforms.RandomCrop(28, padding=4)]
        print("Dataset with basic MNIST augmentation")

    if from_tensor:
        cast = []
    else:
        cast = [transforms.ToTensor()]

    if normalize:
        normal_fn = [transforms.Normalize(mean=MEANS["mnist"], std=STDS["mnist"])]
    else:
        normal_fn = []

    train_transform = transforms.Compose(cast + aug + normal_fn)
    test_transform = transforms.Compose(cast + normal_fn)

    return train_transform, test_transform


class _RepeatSampler(object):
    """Sampler that repeats forever.
    Args:
        sampler (Sampler)
    """

    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        while True:
            yield from iter(self.sampler)

    def __len__(self):
        return len(self.sampler)


class ClassBatchSampler(object):
    """Intra-class batch sampler"""

    def __init__(self, cls_idx, batch_size, drop_last=True):
        self.samplers = []
        for indices in cls_idx:
            n_ex = len(indices)
            sampler = torch.utils.data.SubsetRandomSampler(indices)
            batch_sampler = torch.utils.data.BatchSampler(
                sampler, batch_size=min(n_ex, batch_size), drop_last=drop_last
            )
            self.samplers.append(iter(_RepeatSampler(batch_sampler)))

    def __iter__(self):
        while True:
            for sampler in self.samplers:
                yield next(sampler)

    def __len__(self):
        return len(self.samplers)


class MultiEpochsDataLoader(torch.utils.data.DataLoader):
    """Multi epochs data loader"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._DataLoader__initialized = False
        self.batch_sampler = _RepeatSampler(self.batch_sampler)
        self._DataLoader__initialized = True
        self.iterator = super().__iter__()  # Init iterator and sampler once

        self.convert = None
        if self.dataset[0][0].dtype == torch.uint8:
            self.convert = transforms.ConvertImageDtype(torch.float)

        if self.dataset[0][0].device == torch.device("cpu"):
            self.device = "cpu"
        else:
            self.device = "cuda"

    def __len__(self):
        return len(self.batch_sampler)

    def __iter__(self):
        for i in range(len(self)):
            data, target = next(self.iterator)
            if self.convert != None:
                data = self.convert(data)
            yield data, target


class ClassMemDataLoader:
    """Class-wise sampling from GPU-resident data, with pinned CPU fallback."""

    def __init__(self, dataset, batch_size, drop_last=False, device="cuda"):
        self.device = device
        self.batch_size = batch_size
        self.dataset = dataset

        # Materialize the current domain and convert its storage format once.
        self.data = torch.stack([d[0] for d in dataset])
        if self.data.dtype == torch.uint8:
            self.data = self.data.float().div_(255.0)
        if self.data.ndim == 4:
            self.data = self.data.contiguous(memory_format=torch.channels_last)

        # Keep images on the GPU when memory permits.
        self._gpu_resident = False
        if self.device == "cuda":
            try:
                self.data = self.data.to(self.device, non_blocking=True)
                self._gpu_resident = True
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                torch.cuda.empty_cache()
                self.data = self.data.pin_memory()
        else:
            self.data = self.data.pin_memory()

        if not hasattr(dataset, "targets"):
            self.targets = torch.tensor([d[1] for d in dataset], device=device)
        else:
            self.targets = torch.as_tensor(dataset.targets, dtype=torch.long, device=device)

        sampler = torch.utils.data.SubsetRandomSampler(range(len(dataset)))
        self.batch_sampler = torch.utils.data.BatchSampler(sampler, batch_size, drop_last)
        self.iterator = iter(_RepeatSampler(self.batch_sampler))

        self.nclass = int(self.targets.max().item()) + 1
        self.cls_idx = [
            (self.targets == c).nonzero(as_tuple=True)[0].tolist() for c in range(self.nclass)
        ]

        self.class_sampler = ClassBatchSampler(self.cls_idx, batch_size, drop_last=True)
        self.cls_targets = torch.arange(self.nclass, device=self.device).repeat(batch_size, 1).T

        # Conversion has already been applied to the complete tensor.
        self.convert = None

    def class_sample(self, c, ipc=-1):
        # Sample indices on the device holding the images.
        if ipc > 0:
            pool = torch.as_tensor(
                self.cls_idx[c],
                device=(self.device if self._gpu_resident else "cpu"),
                dtype=torch.long,
            )
            if ipc > pool.numel():
                pos = torch.randint(0, pool.numel(), (ipc,), device=pool.device)
                idx = pool[pos]
            else:
                idx = pool[torch.randperm(pool.numel(), device=pool.device)[:ipc]]
        else:
            idx_list = next(self.class_sampler.samplers[c])
            idx = torch.as_tensor(
                idx_list, device=(self.device if self._gpu_resident else "cpu"), dtype=torch.long
            )

        # Gather the batch and transfer it if needed.
        if self._gpu_resident:
            data = self.data.index_select(0, idx)
        else:
            cpu_batch = self.data.index_select(0, idx.cpu())
            if not cpu_batch.is_pinned():
                cpu_batch = cpu_batch.pin_memory()
            data = cpu_batch.to(self.device, non_blocking=True)

        # Match the label count to the sampled batch.
        if ipc > 0 and ipc != self.batch_size:
            target = torch.full((idx.numel(),), c, dtype=torch.long, device=self.device)
        else:
            target = self.cls_targets[c]
        return data, target

    def sample(self):
        idx_list = next(self.iterator)
        idx = torch.as_tensor(
            idx_list, device=(self.device if self._gpu_resident else "cpu"), dtype=torch.long
        )
        if self._gpu_resident:
            data = self.data.index_select(0, idx)
        else:
            cpu_batch = self.data.index_select(0, idx.cpu())
            if not cpu_batch.is_pinned():
                cpu_batch = cpu_batch.pin_memory()
            data = cpu_batch.to(self.device, non_blocking=True)

        target = self.targets.index_select(0, idx.to(self.targets.device))
        return data, target

    def __len__(self):
        return len(self.batch_sampler)

    def __iter__(self):
        for _ in range(len(self)):
            data, target = self.sample()
            yield data, target
