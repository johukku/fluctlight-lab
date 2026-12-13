"""Research-only accounting for a passive observer. Never supplied to the actor."""
import numpy as np

from fluctlight.cell_audit import cell_audit
from fluctlight.observer_reference import check_prediction

GROUPS = ("outside", "overlap", "eat_center", "first", "revisit", "wall", "body", "reserve")
PRIOR = np.array([.2] * 9 + [0.] * 11)
N_OUTPUT = len(PRIOR)


def normalized(x):
    u = np.concatenate((np.ones((*x.shape[:-1], 1)), x), axis=-1)
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


def controls(x, actions, target, train, probe_x, probe_actions):
    """Run comparison learners on the same stream. Return their central food predictions."""
    n, t = actions.shape
    obs = normalized(np.concatenate((x, probe_x), axis=1))
    act = np.eye(5)[np.concatenate((actions, probe_actions), axis=1)]
    predictions = {}
    for name, inputs in (("bias", np.ones((n, len(obs[0]), 1))),
                         ("no_action", obs), ("only_action", act),
                         ("additive", np.concatenate((obs, act), axis=-1)/np.sqrt(2))):
        # Independent output columns: only the centre is needed for the external contrast.
        w = np.zeros((n, inputs.shape[-1]))
        for j in range(t):
            u = inputs[:, j]
            err = target[:, j, 4] - (.2 + (u*w).sum(1))
            w += (.4 * train[:, j] * err)[:, None] * u
        predictions[name] = .2 + np.einsum("npi,ni->np", inputs[:, t:], w)
    return predictions


def internal(x, actions, target, held, model, cells):
    """Score each held-out transition at every subsequent update, never before collection."""
    t = len(actions)
    test = np.flatnonzero(held)
    if not test.size:
        raise ValueError("No evaluation event in a complete life")
    u = normalized(x[test])
    estimates = np.empty((t, len(test), N_OUTPUT))
    for a in range(5):
        sel = actions[test] == a
        estimates[:, sel] = PRIOR + np.einsum("ki,tij->tkj", u[sel], model[:, a])
    loss = (estimates - target[test])**2
    membership = test[None, :] <= np.arange(t)[:, None]
    size = membership.sum(1)
    after = (loss.mean(2)*membership).sum(1) / np.maximum(1, size)
    change = np.r_[0., after[:-1] - after[1:]]
    change[test[0]] = 0.
    progress = np.where(held, 0., change)
    exchange = np.where(held, change, 0.)
    residual = abs((progress+exchange).sum() - (after[test[0]] - after[-1]))

    # At each training step, the same pre/post set is used for all component differences.
    scored = membership & ~held[:, None]
    delta = np.zeros_like(loss)
    delta[1:] = loss[:-1] - loss[1:]
    groups = np.column_stack((cells["kinds"][test], np.full((len(test), 9), 5),
                              np.full(len(test), 6), np.full(len(test), 7)))
    by_group = np.zeros((t, len(GROUPS)))
    group_n = np.zeros_like(by_group, dtype=np.int32)
    for k in range(len(GROUPS)):
        used = scored[:, :, None] & (groups[None, :, :] == k)
        group_n[:, k] = used.sum((1, 2))
        by_group[:, k] = (delta*used).sum((1, 2))
    if not np.allclose(by_group.sum(1), progress*size*N_OUTPUT, atol=1e-6):
        raise RuntimeError("Component gains do not sum to the measured improvement")

    # Stamp already includes last change time. Treat the current training example as seen.
    ids = cells["target_ids"][test]
    matches = []
    for key in ("input_ids", "target_ids"):
        train_ids = cells[key][:t]
        first = np.full(256*(t+1), t, int)
        rows, cols = np.nonzero((train_ids >= 0) & ~held[:, None])
        np.minimum.at(first, train_ids[rows, cols], rows)
        matches.append(first[ids][None, :, :] <= np.arange(t)[:, None, None])
    eligible = scored[:, :, None] & (ids >= 0)
    duplicate = eligible & (matches[0] | matches[1])
    only_input = eligible & matches[0] & ~matches[1]
    clean = eligible & ~duplicate
    return dict(progress=progress, exchange=exchange, valid_eval=size, eval_loss=after,
                delta_sum=by_group, delta_n=group_n, duplicate_n=duplicate.sum((1, 2)),
                only_input_n=only_input.sum((1, 2)), clean_n=clean.sum((1, 2)),
                clean_delta=(delta[:, :, :9]*clean).sum((1, 2)),
                duplicate_delta=(delta[:, :, :9]*duplicate).sum((1, 2))), residual


def audit_world(seed, food, res, split):
    live = res["action"] >= 0
    t = int(live.sum())
    held = split[:t]
    cells = cell_audit(food, res["action"], split)
    x, y, a, pred, model = (res[k][:t] for k in ("obs", "target", "action", "prediction", "model"))
    if not np.array_equal(cells["actual"][:t], y[:, :9]):
        raise ValueError("Post-action food mismatch")
    if not np.array_equal(cells["kinds"][:t] == 0, y[:, 9:18]):
        raise ValueError("Wall mismatch")
    if not np.array_equal(x[1:], y[:-1]):
        raise ValueError("Sequence alignment mismatch")
    values, residual = internal(x, a, y, held, model, cells)
    err = check_prediction(x, a, y, held, pred, model, values["progress"], values["exchange"])
    result = {k: np.pad(v, [(0, len(live)-t)] + [(0, 0)]*(v.ndim-1)) for k, v in values.items()}
    result.update({k: v for k, v in cells.items() if k != "actual"})
    redrawn = np.random.default_rng(seed+300000).random((len(live), 9)) < .2
    result["redrawn"] = redrawn
    return result, err, residual


def average(values, mask):
    """Mean of within-map means, keeping the number of contributing maps."""
    axes = tuple(range(1, mask.ndim))
    counts = mask.sum(axis=axes)
    sums = np.where(mask, values, 0.).sum(axis=axes, dtype=np.float64)
    return describe(sums, counts)


def describe(sums, counts):
    ok = counts > 0
    v = sums[ok] / counts[ok]
    return dict(items=int(counts.sum()), n=int(ok.sum()),
                mean=float(v.mean()) if len(v) else None,
                sd=float(v.std(ddof=1)) if len(v) > 1 else None)


def components(r, audit, held):
    live = r["action"] >= 0
    updated = live & ~held
    loss = (r["target"].astype(float) - r["prediction"])**2
    out = {}
    for k, name in enumerate(GROUPS):
        if k < 5:
            mask = audit["kinds"] == k
            stats = dict(model=average(loss[:, :, :9], mask))
            for key in ("shift", "history"):
                stats[key] = average((audit[key] - r["target"][:, :, :9])**2, mask)
            stats["empty"] = average(r["target"][:, :, :9]**2, mask)
            if name == "first":
                stats["prior"] = average((r["target"][:, :, :9]-.2)**2, mask)
                stats["redrawn"] = average((audit["redrawn"] - r["prediction"][:, :, :9])**2, mask)
        else:
            chunk = loss[:, :, (slice(9, 18), slice(18, 19), slice(19, 20))[k-5]]
            stats = dict(model=average(chunk, np.broadcast_to(live[:, :, None], chunk.shape)))
        stats["progress"] = describe(audit["delta_sum"][:, :, k].sum(1), audit["delta_n"][:, :, k].sum(1))
        out[name] = stats
    c = audit["progress"]
    old = audit["duplicate_n"].sum(1)
    new = audit["clean_n"].sum(1)
    eligible = updated & (audit["valid_eval"] > 0)
    time = np.arange(live.shape[1])
    out["internal"] = dict(
        progress=float(c.sum(1).mean()), positive=float(np.maximum(c, 0).sum(1).mean()),
        negative=float(np.minimum(c, 0).sum(1).mean()), exchange=float(audit["exchange"].sum(1).mean()),
        train=int(updated.sum()), saved=int((held & live).sum()), empty_updates=int((updated & ~eligible).sum()),
        early=average(c, eligible & (time < 10)), late=average(c, eligible & (time >= 10)),
        clean=describe(audit["clean_delta"].sum(1), new),
        duplicate=describe(audit["duplicate_delta"].sum(1), old),
        only_input=int(audit["only_input_n"].sum()), overlap=describe(old, new+old),
        survived=int(r["alive"][:, -1].sum()), moved=int(((r["action"] < 4) & live).sum()),
        eat_actions=int((r["action"] == 4).sum()), ate=int((r["eaten"] > 0).sum()))
    return out
