"""Dataset presets and image-per-class budgets."""

import json
from argparse import Namespace
from pathlib import Path

PRESETS = {"R-MNIST": "rmnist.json", "Seq-CORe50": "core50.json", "PACS": "pacs.json"}


def load_config(dataset, ipc=10, seed=0, data_root="data"):
    if dataset not in PRESETS or ipc not in (10, 20):
        raise ValueError("Supported datasets: R-MNIST, Seq-CORe50, PACS; IPC: 10 or 20.")
    config_path = Path(__file__).resolve().parent.parent / "configs" / PRESETS[dataset]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.update(
        dataset_name=dataset,
        ipc=ipc,
        seed=seed,
        lr_img=float(ipc),
        data_root=str(Path(data_root).expanduser().resolve()),
    )
    return Namespace(**config)
