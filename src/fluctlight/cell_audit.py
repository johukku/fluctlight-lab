import numpy as np

_OFFS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 0), (0, 1), (1, -1), (1, 0), (1, 1))
_DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))


def cell_audit(food, actions, held):
    acts = np.asarray(actions, dtype=np.int32)
    T = int(acts.shape[0])
    if len(held) != T:
        raise ValueError("held length must match actions length")
    g = np.array(food, dtype=np.float32, copy=True)
    if g.shape != (16, 16) or g[8, 8] != 0:
        raise ValueError("Expected the 16x16 forager map with empty start")
    stamp = np.zeros((16, 16), dtype=np.int32)
    seen = np.zeros((16, 16), dtype=bool)
    mem = np.full((16, 16), 0.2, dtype=np.float32)
    input_ids = np.full((T, 9), -1, dtype=np.int32)
    target_ids = np.full((T, 9), -1, dtype=np.int32)
    kinds = np.full((T, 9), -1, dtype=np.int8)
    shift = np.zeros((T, 9), dtype=np.float32)
    history = np.zeros((T, 9), dtype=np.float32)
    actual = np.zeros((T, 9), dtype=np.float32)
    r, c, dead = 8, 8, False
    for t in range(T):
        a = int(acts[t])
        if a < -1 or a > 4 or (dead and a >= 0):
            raise ValueError("Invalid action or resurrection")
        if a < 0:
            dead = True
            continue
        cur = {}
        for k, (dr, dc) in enumerate(_OFFS):
            rr, cc = r + dr, c + dc
            if 0 <= rr < 16 and 0 <= cc < 16:
                v = g[rr, cc] / 3.0
                input_ids[t, k] = stamp[rr, cc] * 256 + rr * 16 + cc
                cur[(rr, cc)] = v
                seen[rr, cc] = True
                mem[rr, cc] = v
        if 0 <= a < 4:
            nr, nc = r + _DIRS[a][0], c + _DIRS[a][1]
            if 0 <= nr < 16 and 0 <= nc < 16:
                r, c = nr, nc
        elif a == 4 and g[r, c] > 0.0:
            g[r, c] = 0.0
            stamp[r, c] = t + 1
        for k, (dr, dc) in enumerate(_OFFS):
            rr, cc = r + dr, c + dc
            if not (0 <= rr < 16 and 0 <= cc < 16):
                kinds[t, k] = 0
                continue
            target_ids[t, k] = stamp[rr, cc] * 256 + rr * 16 + cc
            actual[t, k] = g[rr, cc] / 3.0
            if a == 4 and k == 4:
                kinds[t, k] = 2
            elif (rr, cc) in cur:
                kinds[t, k] = 1
                shift[t, k] = history[t, k] = cur[(rr, cc)]
            else:
                shift[t, k] = 0.2
                if seen[rr, cc]:
                    kinds[t, k], history[t, k] = 4, mem[rr, cc]
                else:
                    kinds[t, k], history[t, k] = 3, 0.2
    return {"input_ids": input_ids, "target_ids": target_ids, "kinds": kinds, "shift": shift, "history": history, "actual": actual}
