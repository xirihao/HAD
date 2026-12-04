"""Domain sequence, historical anchor and fixed-endpoint evaluation."""

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch import nn

from .data import ClassMemDataLoader
from .datasets import build_stream
from .distill import distill_domain
from .evaluation import evaluate_seen_domains_once
from .metrics import compute_average_forgetting
from .mmd import M3DLoss
from .synthetic import Synthesizer, diffaug


def seed_training(seed):
    # Zero selects unseeded training.
    if seed > 0:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def update_anchor(anchor, current, beta):
    if anchor is None:
        return current.clone()
    w = 1.0 - beta
    return (1.0 - w) * anchor + w * current


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def run(args, output):
    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU and a CUDA-enabled PyTorch installation.")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    seed_training(args.seed)
    torch.cuda.reset_peak_memory_stats()
    write_json(output / "config.json", vars(args))
    write_json(
        output / "environment.json",
        {
            "python": sys.version,
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
        },
    )
    root = Path(__file__).resolve().parent.parent
    sources = (
        [root / "train.py"]
        + list((root / "had").glob("*.py"))
        + list((root / "configs").glob("*.json"))
    )
    write_json(
        output / "code_sha256.json",
        {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    )
    with (output / "train.log").open("w", encoding="utf-8", buffering=1) as handle:

        def log(message):
            print(message, flush=True)
            handle.write(str(message) + "\n")

        stream = build_stream(args)
        trainsets = [loader.dataset for loader in stream.train_loaders]
        testloaders = stream.test_loaders
        manifest = []
        for index, (trainset, testloader) in enumerate(zip(trainsets, testloaders)):
            row = {
                "domain": index,
                "train_count": len(trainset),
                "test_count": len(testloader.dataset),
            }
            if args.dataset == "rot-mnist":
                rotation = trainset.transform.transforms[0]
                row.update(angle=rotation.degrees, rotation_seed=rotation.seed)
            elif args.dataset == "seq-core50-s":
                row.update(
                    session=index + 1, split_seed=3407, class_to_idx=trainset.dataset.class_to_idx
                )
            else:
                row["name"] = stream.domains[index]
            manifest.append(row)
        write_json(output / "domains.json", manifest)
        loss_fn = M3DLoss()
        previous = None
        anchor = None
        mass = 0.0
        accuracy_rows = {}
        domain_stats = []

        for t, trainset in enumerate(trainsets):
            started = time.perf_counter()
            loader_real = ClassMemDataLoader(trainset, batch_size=args.batch_real)
            nch, hs, ws = trainset[0][0].shape
            old_synsets = []
            if t > 0:
                data_old = anchor if args.method == "bconad" else previous[0]
                with torch.no_grad():
                    # Decoder initialization advances the training RNG state.
                    decoder = Synthesizer(args, args.nclass, nch, hs, ws)
                    img_old, tgt_old = decoder.decode(data_old.cuda(), previous[1].cuda())
                old_synsets.append((img_old.detach(), tgt_old.detach()))
                del decoder

            synset = Synthesizer(args, args.nclass, nch, hs, ws)
            if t == 0:
                synset.init(loader_real, init_type=args.init)
            else:
                synset.data = nn.Parameter(previous[0].detach().clone().to(synset.device))
            aug = diffaug(args)
            info = distill_domain(
                args,
                args.nclass,
                synset,
                loader_real,
                aug,
                t,
                "cuda",
                old_synsets,
                loss_fn,
                logger=log,
                coalition_mass=mass,
            )
            mass += info["a_t"]
            previous = (synset.data.detach().cpu().clone(), synset.targets.detach().cpu().clone())
            if args.method == "bconad":
                anchor = update_anchor(anchor, previous[0], args.ema_beta)

            # Evaluation shares the training RNG stream.
            accuracy_rows[t], model = evaluate_seen_domains_once(
                args, synset, testloaders, t, log, device="cuda"
            )
            domain_stats.append(
                {
                    "domain": t,
                    "admission": info["a_t"],
                    "mass": mass,
                    "seconds": time.perf_counter() - started,
                }
            )
            write_json(output / "domain_stats.json", domain_stats)
            write_json(output / "accuracy_rows.json", accuracy_rows)
            # Store the latest completed synthetic set.
            torch.save(
                {"domain": t, "data": previous[0], "targets": previous[1]}, output / "synthetic.pt"
            )
            log(
                f"Domain {t + 1}/{len(trainsets)} complete; mean accuracy = "
                f"{np.mean(accuracy_rows[t][:t + 1]):.4f}%"
            )
            del model, synset, loader_real, old_synsets

        forgetting, curve, matrix = compute_average_forgetting(accuracy_rows)
        # Future-domain placeholders are never measured accuracies.
        matrix[np.triu_indices(len(trainsets), 1)] = np.nan
        np.save(output / "accuracy_matrix.npy", matrix)
        np.savetxt(output / "accuracy_matrix.csv", matrix, delimiter=",", fmt="%.8f")
        summary = {
            "A_T": float(matrix[-1].mean()),
            "F_T": float(forgetting),
            "forgetting_curve": [float(v) for v in curve],
            "domains": len(trainsets),
            "ipc": args.ipc,
            "method": args.method,
            "seed": args.seed,
        }
        write_json(output / "summary.json", summary)
        log(f"Final A_T = {summary['A_T']:.4f}%, F_T = {summary['F_T']:.4f}%")
    return summary
