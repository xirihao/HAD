import numpy as np
import torch
from .model import define_model


def conad_combine(p, s, lam):
    """Class-wise Nash direction, scaled to the plastic gradient norm."""
    p_flat = p.reshape(-1)
    s_flat = s.reshape(-1)
    p_norm = torch.linalg.vector_norm(p_flat)
    s_norm = torch.linalg.vector_norm(s_flat)
    eps = torch.finfo(p.dtype).eps ** 0.5
    if p_norm <= eps:
        return torch.zeros_like(p)
    if s_norm <= eps:
        return p
    ph = p / p_norm
    sh = s / s_norm
    cos = torch.dot(ph.reshape(-1), sh.reshape(-1)).clamp(-1.0, 1.0)
    rho = float(cos)
    lam_f = max(float(lam), 1e-8)
    disc = rho**2 * (lam_f - 1.0) ** 2 + 4.0 * lam_f
    r_raw = (rho * (lam_f - 1.0) + max(disc, 0.0) ** 0.5) / 2.0
    r = torch.as_tensor(r_raw, device=p.device)
    r_eff = 1.0 * r
    m = ph + r_eff * sh
    m_norm = torch.linalg.vector_norm(m)
    if m_norm <= eps:
        return torch.zeros_like(p)
    return p_norm * m / m_norm


def conad_lambda_value(admission, coalition_mass):
    return 1.0 + float(admission) * max(float(coalition_mass) - 1.0, 0.0)


def apply_augmentation(args, aug, img, img_syn, old_synsets, t, c):
    nr = img.shape[0]
    nd = img_syn.shape[0]

    old_chunks = []
    if old_synsets is not None:
        for img_syn_old, target_old in old_synsets:
            data_old_c = img_syn_old[target_old == c]
            if data_old_c.numel() > 0:
                old_chunks.append(data_old_c)

    if old_chunks:
        old_sizes = [chunk.shape[0] for chunk in old_chunks]
        img_aug = aug(torch.cat([img, img_syn] + old_chunks))
        img_aug_r = img_aug[:nr]
        img_aug_d = img_aug[nr : nr + nd]
        img_aug_d_old = []
        offset = nr + nd
        for size in old_sizes:
            img_aug_d_old.append(img_aug[offset : offset + size])
            offset += size
    else:
        img_aug = aug(torch.cat([img, img_syn]))
        img_aug_r = img_aug[:nr]
        img_aug_d = img_aug[nr : nr + nd]
        img_aug_d_old = []

    return img_aug_r, img_aug_d, img_aug_d_old


def distill_domain(
    args,
    nclass,
    synset,
    loader_real,
    aug,
    t,
    device,
    old_synsets,
    m3d_criterion,
    logger=print,
    coalition_mass=0.0,
):
    """Optimize one domain; admission from an iteration weights the next iteration."""
    opt_img = torch.optim.SGD(
        [p for p in synset.parameters()], lr=args.lr_img, momentum=args.mom_img
    )
    use_stability = (t > 0) and (len(old_synsets) > 0)
    lp0 = None  # first-iter plastic loss baseline (per-class mean) for admission gate
    a_t = 0.0  # current-domain admission score (updated each iter)

    for it in range(args.niter):
        n_phi = max(1, args.kphi)
        models = [define_model(args, nclass).to(device) for _ in range(n_phi)]
        for m_ in models:
            m_.train()
            for p_ in m_.parameters():
                p_.requires_grad = False
        model = models[0]  # stability uses phi_0 (plasticity is the bottleneck)
        with torch.no_grad():
            synset.data.clamp_(0.0, 1.0)

        grad_full = torch.zeros_like(synset.data)
        loss_plastic_sum = 0.0
        loss_stable_sum = 0.0

        for c in range(nclass):
            img_real, _ = loader_real.class_sample(c)
            img_syn_c, _ = synset.sample(c, max_size=args.batch_syn_max)
            img_aug_r, img_aug_d, img_aug_d_old = apply_augmentation(
                args, aug, img_real, img_syn_c, old_synsets, t, c
            )

            # plasticity: match current real, averaged over K random phi (multi-phi M3D, lower variance)
            loss_plastic = 0.0
            for m_ in models:
                with torch.no_grad():
                    _, feat_tg = m_(img_aug_r, return_features=True)
                _, feat_m = m_(img_aug_d, return_features=True)
                loss_plastic = loss_plastic + m3d_criterion(feat_m, feat_tg)
            loss_plastic = loss_plastic / n_phi
            # feat (for stability) from phi_0
            _, feat = model(img_aug_d, return_features=True)
            g_plastic = torch.autograd.grad(loss_plastic, synset.data, retain_graph=use_stability)[
                0
            ]
            loss_plastic_sum += float(loss_plastic)

            # stability: match previous snapshot(s)
            loss_stable_val = 0.0
            if use_stability:
                with torch.no_grad():
                    feat_old_list = [model(im, return_features=True)[1] for im in img_aug_d_old]
                if feat_old_list:
                    loss_stable = torch.stack(
                        [m3d_criterion(feat, fo) for fo in feat_old_list]
                    ).mean()
                    gs = torch.autograd.grad(loss_stable, synset.data, allow_unused=True)[0]
                    g_stable = torch.zeros_like(g_plastic) if gs is None else gs
                    loss_stable_sum += float(loss_stable)
                    loss_stable_val = float(loss_stable)
                else:
                    g_stable = torch.zeros_like(g_plastic)
            else:
                g_stable = torch.zeros_like(g_plastic)

            idx_c = torch.nonzero(synset.targets == c, as_tuple=True)[0]
            p_c = g_plastic[idx_c]
            s_c = g_stable[idx_c]
            if not use_stability:
                d_c = p_c
            else:
                lam = conad_lambda_value(a_t, coalition_mass)
                d_c = conad_combine(p_c, s_c, lam)
            grad_full[idx_c] = d_c

        opt_img.zero_grad(set_to_none=True)
        with torch.no_grad():
            synset.data.grad = grad_full
        opt_img.step()
        if lp0 is None:
            lp0 = loss_plastic_sum
        a_t = float(np.clip(1.0 - loss_plastic_sum / (lp0 + 1e-8), 0.0, 1.0))
        if it % 25 == 0 or it == args.niter - 1:
            logger(
                f"[Domain {t}] iter={it} plastic={loss_plastic_sum:.6f} "
                f"stable={loss_stable_sum:.6f} admission={a_t:.6f} mass={coalition_mass:.6f}"
            )
    return {"a_t": a_t}
