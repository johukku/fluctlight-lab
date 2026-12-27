"""Exp 27: CPU reference on recorded choices. No policy or device imports."""

import numpy as np

from fluctlight.return_stats import TOLERANCE, primary_rows

DIR = np.array([[-1, 0], [0, 1], [1, 0], [0, -1], [0, 0]])
OFFSET = np.indices((3, 3)).reshape(2, 9).T - 1
PRIOR = np.array([0.2] * 9 + [0.0] * 11)
STAGES = ("1-7", "8-14", "15-end")
PARTS = (
    "food",
    "wall",
    "body",
    "reserve",
    "first",
    "independent",
    "overlap",
    "revisit",
    "same_cell",
    "exchange",
    "held",
    "updates",
    "matches",
    "blank",
    "eval_size",
    "clips",
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay(foods, split, record, errors, device=None, noise=None):
    """Rebuild physics, predictions, held-example errors and policy updates in float64."""
    shape = record["action"].shape
    n, arms, steps = shape
    require((arms, steps) == (4, 96) and split.shape == (n, 96), "unexpected record")
    require((split.reshape(n, 24, 4).sum(-1) == 1).all(), "holdout schedule")
    m = n * 4
    i = np.arange(m)
    a = record["action"].reshape(m, steps).astype(int)
    held = split.repeat(4, 0)
    grid = foods.repeat(4, 0).astype(float)
    loc = np.full((m, 2), 8)
    body = np.full(m, 6.0)
    store = np.full(m, 2.0)
    live = np.ones(m, bool)
    seen = np.zeros_like(grid, bool)
    model = np.zeros((m, 5, 21, 20))
    actor = np.tile([1.5, 2.5, -3.0, 0.0, 0.0, 0.0], (m, 1))
    base = np.zeros(m)
    trace = np.zeros_like(actor)
    count = np.zeros(m, int)
    inputs = np.zeros((m, 24, 21))
    labels = np.zeros((m, 24, 20))
    choices = np.full((m, 24), -1)
    codes = np.zeros((m, 24, 9), int)
    cells = np.full_like(codes, -1)
    last_loss = np.zeros(m)
    parts = np.zeros((m, 3, len(PARTS)))
    ext = np.zeros((m, 4))
    max_shift = 0.0
    repeat = np.zeros((m, 3), int)
    if noise is not None:
        noise = noise.repeat(4, 0)

    def view():
        r, c = (loc[:, None] + OFFSET).transpose(2, 0, 1)
        wall = (r < 0) | (c < 0) | (r >= 16) | (c >= 16)
        r, c = r.clip(0, 15), c.clip(0, 15)
        values = np.where(wall, 0.0, grid[i[:, None], r, c] / 3)
        ids = np.where(wall, -1, r * 16 + c)
        return np.column_stack((values, wall, body / 10, store / 10)), ids

    def observed(key, t):
        source = record if key in record else device
        return source[key][:, :, t].reshape((m,) + source[key].shape[3:])

    def compare(t, key, ref, valid=None, exact=False):
        actual = observed(key, t)
        if valid is not None:
            actual, ref = actual[valid], ref[valid]
        diff = np.max(np.abs(actual.astype(float) - ref), initial=0.0)
        require(diff <= (0 if exact else TOLERANCE), f"{key} at {t + 1}: {diff}")
        errors[key] = max(errors.get(key, 0.0), float(diff))

    eval_pred = np.zeros_like(labels)
    for t in range(steps):
        period = 0 if t < 7 else (1 if t < 14 else 2)
        require(np.array_equal(a[:, t] >= 0, live) and np.all(a[:, t] < 5), "dead action")
        act = a[:, t].clip(0)
        obs, old_ids = view()
        r0, c0 = np.nonzero(old_ids >= 0)
        seen.reshape(m, -1)[r0, old_ids[r0, c0]] = True
        u = np.column_stack((np.ones(m), obs))
        u /= np.linalg.norm(u, axis=1)[:, None]
        old = model[i, act]
        pred = PRIOR + np.einsum("bi,bij->bj", u, old)
        if device is not None:
            compare(t, "prediction", pred, live)
            compare(t, "obs", obs, live)
        hunger = 1 - body / 10
        feat = np.zeros((m, 5, 6))
        feat[:, :4, 0] = obs[:, [1, 5, 7, 3]]
        feat[:, 4, 1] = obs[:, 4]
        feat[:, :4, 2] = obs[:, [10, 14, 16, 12]]
        feat[:, 4, 3] = 1
        feat[:, :, 4] = (feat[:, :, 0] + feat[:, :, 1]) * hunger[:, None]
        feat[:, :, 5] = (feat[:, :, 0] + feat[:, :, 1]) * np.minimum(store / 10, 1.0)[:, None]
        logits = np.einsum("bij,bj->bi", feat, actor)
        prob = np.exp(logits - logits.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        if noise is not None:
            rank = logits + noise[:, t]
            disadvantage = np.where(live, rank.max(1) - rank[i, act], 0)
            max_shift = max(max_shift, float(disadvantage.max()))
            require(max_shift <= TOLERANCE, "choice inconsistent with recorded history")
        trace = 0.8 * trace + feat[i, act] - np.einsum("bj,bjk->bk", prob, feat)
        loc = np.clip(loc + DIR[np.where(live, act, 4)], 0, 15)
        y, x = loc.T
        eaten = grid[i, y, x] * (act == 4) * live
        grid[i, y, x] -= eaten
        store += np.maximum(0.0, body + eaten - 10.0)
        body = np.minimum(10.0, body + eaten)
        spent = np.where(live, np.minimum(0.5625, body + store), 0.0)
        body -= spent
        refill = np.minimum(store, np.maximum(0.0, 1.0 - body))
        body += refill
        store -= refill
        alive = body + store > 0
        target, new_ids = view()
        if device is not None:
            compare(t, "target", target, live)
        for key, ref in (
            ("x", x),
            ("y", y),
            ("body", body),
            ("reserve", store),
            ("eaten", eaten),
            ("alive", alive),
            ("spent", spent),
        ):
            compare(t, key, ref, exact=True)
        require(
            np.array_equal(
                grid.sum((1, 2)) + body + store,
                foods.sum((1, 2)).repeat(4) + 8 - record["spent"][:, :, : t + 1].sum(2).ravel(),
            ),
            "ledger",
        )
        save = held[:, t] & live
        train = ~held[:, t] & live
        ids = np.flatnonzero(save)
        at = (ids, count[ids])
        inputs[at], labels[at], choices[at] = u[ids], target[ids], act[ids]
        # Cell class at collection, never exposed to the actor.
        overlap = (new_ids[:, :, None] == old_ids[:, None, :]).any(2)
        known = seen.reshape(m, -1)[i[:, None], new_ids.clip(0)]
        kind = np.where(new_ids < 0, 0, np.where(overlap, 1, np.where(known, 4, 3)))
        kind[act == 4, 4] = 2
        codes[at] = kind[ids]
        cells[at] = new_ids[ids]
        count += save
        # Invalidate references after food has changed, before measuring same-version overlap.
        cells[
            (cells == (y * 16 + x)[:, None, None])
            & (eaten > 0)[:, None, None]
            & (np.arange(24)[None, :, None] < (count - save)[:, None, None])
        ] = -1
        delta_w = 0.4 * u[:, :, None] * (target - pred)[:, None, :] * train[:, None, None]
        model[i, act] = old + delta_w
        if device is not None:
            compare(t, "updated", model[i, act], live)
        eval_pred[at] = pred[ids]
        current = np.arange(24)[None, :] < count[:, None]
        old_loss = (((eval_pred - labels) ** 2).mean(-1) * current).sum(1) / np.maximum(1, count)
        exchange = np.where(save & (count > 1), last_loss - old_loss, 0.0)
        match = (choices == act[:, None]) & train[:, None]
        before = eval_pred.copy()
        eval_pred += np.einsum("bki,bij->bkj", inputs, delta_w) * match[..., None]
        den = 20 * np.maximum(1, count)
        delta = ((before - labels) ** 2 - (eval_pred - labels) ** 2) / den[:, None, None]
        last_loss = old_loss - delta.sum((1, 2))
        gains = delta.sum(1)
        food = gains[:, :9].sum(-1)
        wall = gains[:, 9:18].sum(-1)
        b, s = gains[:, 18:].T
        total = food + wall + b + s
        given = np.choose(i % 4, [np.zeros(m), total, food + wall, b + s])
        reward = hunger**2 - (1 - body / 10) ** 2
        mod = np.where(live, reward + given - base, 0.0)
        base += 0.1 * mod
        raw = actor + 1.5 * mod[:, None] * trace
        actor = raw.clip(-4, 4)
        for key, ref in (
            ("progress", total),
            ("delivered", given),
            ("exchange", exchange),
            ("food_gain", food),
            ("wall_gain", wall),
            ("body_gain", b + s),
            ("reward", reward),
            ("baseline", base),
        ):
            compare(t, key, ref)
        if device is not None:
            for key, ref in (
                ("components", gains),
                ("modulator", mod),
                ("weights", actor),
                ("eval_loss", last_loss),
            ):
                compare(t, key, ref)
            # Check each policy update at its actual previous weights; keep the running trace.
            actor = observed("weights", t).astype(float)
        first = codes == 3
        fresh = ((before[:, :, :9] - 0.2) ** 2 - (eval_pred[:, :, :9] - 0.2) ** 2) / den[:, None, None]
        actual = delta[:, :, :9]
        # A food cell in the held target and the current training target, unchanged since collection.
        shared = np.zeros_like(first)
        for k in range(9):
            shared |= (cells == new_ids[:, None, k : k + 1]) & (cells >= 0)

        def amount(mask, values=actual):
            return (values * mask).sum((1, 2))

        parts[:, period] += np.column_stack(
            (
                food,
                wall,
                b,
                s,
                amount(first),
                amount(first, fresh),
                amount(codes == 1),
                amount(codes == 4),
                amount(shared),
                exchange,
                save,
                train,
                match.sum(1),
                train & (count == 0),
                count * train,
                observed("clipped", t),
            )
        )
        repeat[:, period] += (shared * match[:, :, None]).sum((1, 2))
        if t == 13:
            require(alive.all(), "early death")
            for j, (cell, move) in enumerate(((5, 1), (5, 3), (3, 1), (3, 3))):
                pr = np.zeros(21)
                pr[[0, 1 + cell, 19, 20]] = (1.0, 1.0, 0.6, 0.2)
                ext[:, j] = 0.2 + np.einsum("bi,i->b", model[:, move, :, 4], pr / np.linalg.norm(pr))
            if device is not None:
                diff = abs(ext - device["probe14"].reshape(m, 4)).max()
                require(diff < TOLERANCE, "probe mismatch")
                errors["probe14"] = max(errors.get("probe14", 0.0), float(diff))
        live = alive
    if noise is not None:
        errors["choice_margin"] = max(errors.get("choice_margin", 0.0), max_shift)
    rows = primary_rows(record)
    rows.update(
        parts=parts.reshape(n, 4, 3, -1), same_cells=repeat.reshape(n, 4, 3), probes=ext.reshape(n, 4, 4)
    )
    return rows
