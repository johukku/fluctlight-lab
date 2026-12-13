def check_prediction(x, actions, y, held, predictions, weights, progress, exchange):
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    actions = np.asarray(actions)
    held = np.asarray(held)
    predictions = np.asarray(predictions, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    progress = np.asarray(progress, dtype=np.float64)
    exchange = np.asarray(exchange, dtype=np.float64)

    if x.ndim != 2 or x.shape[1] != 20 or x.shape[0] > 96:
        raise ValueError("Invalid shape for x")
    t_len = x.shape[0]
    if (
        y.shape != (t_len, 20)
        or actions.shape != (t_len,)
        or held.shape != (t_len,)
        or predictions.shape != (t_len, 20)
        or weights.shape != (t_len, 5, 21, 20)
        or progress.shape != (t_len,)
        or exchange.shape != (t_len,)
    ):
        raise ValueError("Mismatched input shapes")
    if held.dtype != np.bool_:
        raise ValueError("held must be boolean")
    if actions.dtype == np.bool_ or not np.issubdtype(actions.dtype, np.integer):
        raise ValueError("actions must be integer")
    if t_len > 0 and (np.any(actions < 0) or np.any(actions > 4)):
        raise ValueError("actions out of range [0, 4]")
    for arr in (x, y, predictions, weights, progress, exchange):
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite values detected")

    if t_len == 0:
        return 0.0

    w = np.zeros((5, 21, 20), dtype=np.float64)
    base = np.zeros(20, dtype=np.float64)
    base[:9] = 0.2

    ref_pred = np.empty((t_len, 20), dtype=np.float64)
    ref_w = np.empty((t_len, 5, 21, 20), dtype=np.float64)
    ref_prog = np.zeros(t_len, dtype=np.float64)
    ref_exch = np.zeros(t_len, dtype=np.float64)

    eu = np.empty((t_len, 21), dtype=np.float64)
    ea = np.empty(t_len, dtype=np.int64)
    ey = np.empty((t_len, 20), dtype=np.float64)
    n_eval = 0

    def eval_loss(count):
        p_eval = base + np.einsum("ni,nij->nj", eu[:count], w[ea[:count]])
        return float(np.mean((ey[:count] - p_eval) ** 2))

    for t in range(t_len):
        u = np.empty(21, dtype=np.float64)
        u[0] = 1.0
        u[1:] = x[t]
        u /= np.linalg.norm(u)
        a = int(actions[t])
        p = base + u @ w[a]
        ref_pred[t] = p

        if held[t]:
            old_loss = eval_loss(n_eval) if n_eval > 0 else 0.0
            eu[n_eval] = u
            ea[n_eval] = a
            ey[n_eval] = y[t]
            n_eval += 1
            if n_eval > 1:
                ref_exch[t] = old_loss - eval_loss(n_eval)
        else:
            old_loss = eval_loss(n_eval) if n_eval > 0 else 0.0
            w[a] += 0.4 * np.outer(u, y[t] - p)
            if n_eval > 0:
                ref_prog[t] = old_loss - eval_loss(n_eval)

        ref_w[t] = w

    return float(
        max(
            np.max(np.abs(predictions - ref_pred)),
            np.max(np.abs(weights - ref_w)),
            np.max(np.abs(progress - ref_prog)),
            np.max(np.abs(exchange - ref_exch)),
        )
    )
