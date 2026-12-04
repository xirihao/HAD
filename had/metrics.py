def compute_average_forgetting(task_accuracy_dict):
    """Return final average forgetting, its per-stage curve and the accuracy matrix.

    Each dictionary key is a training stage; its value contains per-domain
    accuracies after that stage. Historical maxima include the current stage.
    """
    import numpy as np

    # Rows correspond to training stages; columns correspond to test domains.
    T = len(task_accuracy_dict)
    max_len = max(len(v) for v in task_accuracy_dict.values())
    A = np.full((T, max_len), np.nan, dtype=float)
    for t in range(T):
        row = np.asarray(task_accuracy_dict[t], dtype=float)
        A[t, : len(row)] = row

    # Average forgetting over previously learned domains at each stage.
    forgetting_curve = []
    for t in range(T):
        if t == 0:
            forgetting_curve.append(0.0)
            continue
        fks = []
        for k in range(t):
            past = A[k : t + 1, k]
            max_past = np.nanmax(past)
            curr = A[t, k]
            if np.isnan(curr):
                continue
            fks.append(max(0.0, float(max_past - curr)))
        F_t = float(np.mean(fks)) if fks else 0.0
        forgetting_curve.append(F_t)

    # Final-stage forgetting.
    final_fks = []
    t = T - 1
    for k in range(T - 1):
        past = A[k:T, k]
        max_past = np.nanmax(past)
        curr = A[t, k]
        if np.isnan(curr):
            continue
        final_fks.append(max(0.0, float(max_past - curr)))
    F_final = float(np.mean(final_fks)) if final_fks else 0.0

    return F_final, forgetting_curve, A
