# Classifier-training utilities based on
# https://github.com/dyhan0920/PyramidNet-PyTorch/blob/master/train.py
import time
import numpy as np
import torch
from torch import nn
from .augment import DiffAug
from .model import define_model
from .utils import AverageMeter, accuracy, random_indices, rand_bbox


def train_epoch(
    args,
    train_loader,
    model,
    criterion,
    optimizer,
    aug=None,
    mixup="vanilla",
):
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    model.train()

    end = time.time()

    for i, (input, target) in enumerate(train_loader):

        input = input.to("cuda", non_blocking=True)
        target = target.to("cuda", non_blocking=True)

        data_time.update(time.time() - end)

        if aug != None:
            with torch.no_grad():
                input = aug(input)

        r = np.random.rand(1)
        if r < args.mix_p and mixup == "cut":
            # generate mixed sample
            lam = np.random.beta(args.beta, args.beta)
            rand_index = random_indices(target, nclass=args.nclass)

            target_b = target[rand_index]
            bbx1, bby1, bbx2, bby2 = rand_bbox(input.size(), lam)
            input[:, :, bbx1:bbx2, bby1:bby2] = input[rand_index, :, bbx1:bbx2, bby1:bby2]
            ratio = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (input.size()[-1] * input.size()[-2]))

            output = model(input)
            loss = criterion(output, target) * ratio + criterion(output, target_b) * (1.0 - ratio)
        else:
            # compute output
            output = model(input)
            loss = criterion(output, target)

        # measure accuracy and record loss
        acc1, acc5 = accuracy(output.data, target, topk=(1, 5))

        losses.update(loss.item(), input.size(0))
        top1.update(acc1.item(), input.size(0))
        top5.update(acc5.item(), input.size(0))

        # compute gradient and do SGD step
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

    return top1.avg, top5.avg, losses.avg


def validate(val_loader, model, criterion):
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # switch to evaluate mode
    model.eval()

    end = time.time()
    for i, data in enumerate(val_loader):

        input = data[0].cuda()
        target = data[1].cuda()
        output = model(input)

        loss = criterion(output, target)

        # measure accuracy and record loss
        acc1, acc5 = accuracy(output.data, target, topk=(1, 5))

        losses.update(loss.item(), input.size(0))

        top1.update(acc1.item(), input.size(0))
        top5.update(acc5.item(), input.size(0))

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

    return top1.avg, top5.avg, losses.avg


def train_eval_model_once(args, synset, logger, device="cuda"):
    """Train ONE evaluation model on the current condensed set (no per-domain retraining)."""
    train_loader = synset.loader(args, args.augment)
    model = define_model(args, args.nclass, logger=logger).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), args.lr, momentum=args.momentum, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[2 * args.epochs // 3, 5 * args.epochs // 6], gamma=0.2
    )

    if args.dsa:
        aug = DiffAug(strategy=args.dsa_strategy, batch=False)
    else:
        aug = None

    for epoch in range(1, args.epochs + 1):
        acc1_tr, acc5_tr, loss_tr = train_epoch(
            args, train_loader, model, criterion, optimizer, aug, mixup=args.mixup
        )
        if (epoch % args.epoch_print_freq == 0) or epoch == args.epochs:
            logger(
                "(Eval Train) [Epoch {0}/{1}] Top1 {top1:.1f} Top5 {top5:.1f} Loss {loss:.3f}".format(
                    epoch, args.epochs, top1=acc1_tr, top5=acc5_tr, loss=loss_tr
                )
            )
        scheduler.step()
    return model, criterion


def evaluate_seen_domains_once(args, synset, testloaders, upto_task, logger, device="cuda"):
    """Train one model, validate the SAME model on every seen test domain."""
    model, criterion = train_eval_model_once(args, synset, logger, device=device)
    task_results = []
    for test_idx, testloader in enumerate(testloaders):
        if test_idx > upto_task:
            task_results.append(0.0)
            continue
        acc1, acc5, loss_val = validate(testloader, model, criterion)
        task_results.append(float(acc1))
        logger(
            f"->->->->->->->->->->->->-> [Task {upto_task}] {test_idx}-th Task Result: "
            f"{acc1:.2f} Top5 {acc5:.2f} Loss {loss_val:.4f}"
        )
    return task_results, model
