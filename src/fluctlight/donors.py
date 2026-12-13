"""Age-matched feedback from independent learning donors, experiment 07."""
import numpy as np


def assemble_donors(n, steps, generate, *, stride=1024, limit=1024, batch=512):
    """Use the first candidate still active at each age. Never sample by recipient outcome.

    generate(seeds, steps) returns donor actions, modulators, raw rewards and finite flags.
    Lengths include the last action. -1 denotes an unexamined candidate.
    """
    if not 0 < n <= stride or steps < 1:
        raise ValueError("Each recipient needs a separate seed stream")
    sources = np.full((n, steps), -1, np.int32)
    signal = np.full((n, steps), np.nan, np.float32)
    lengths = np.full((n, limit), -1, np.int16)
    cursor = np.zeros(n, int)
    age = np.arange(steps)
    for j in range(limit):
        pending = np.flatnonzero(cursor < steps)
        if not pending.size:
            break
        for start in range(0, len(pending), batch):
            rows = pending[start:start+batch]
            seeds = 1_000_000 + stride * j + rows
            # Pad only the computation, discarding duplicate rows before selection.
            size = min(batch, max(16, 1 << (len(rows)-1).bit_length()))
            padded = np.pad(seeds, (0, size-len(rows)), mode="edge")
            act, mod, reward, finite = (x[:len(rows)] for x in generate(tuple(map(int, padded)), steps))
            active = act != -1
            life = active.sum(1)
            if not finite.all() or not np.array_equal(active, age < life[:, None]) or (life == 0).any():
                raise ValueError("Invalid donor life or nonfinite computation")
            # Rebuild each donor's own baseline from birth, not from the time of handoff.
            base = np.zeros(len(rows), np.float32)
            for t in range(steps):
                expected = np.where(active[:, t], reward[:, t] - base, 0)
                if not np.allclose(expected, mod[:, t], rtol=0, atol=5e-6):
                    raise ValueError("Donor signal inconsistent with reward history")
                base += np.float32(.1) * expected
            lengths[rows, j] = life
            fill = active & (age >= cursor[rows, None])
            i, t = np.nonzero(fill)
            signal[rows[i], t] = mod[i, t]
            sources[rows[i], t] = seeds[i]
            cursor[rows] = np.maximum(cursor[rows], life)
    if np.any(cursor != steps) or not np.isfinite(signal).all():
        raise RuntimeError("Insufficient living donors")
    # Independently recover first eligible indices from running maximum lifetimes.
    used = int((lengths > 0).sum(1).max())
    lengths = lengths[:, :used]
    for row, life in enumerate(lengths):
        first = np.searchsorted(np.maximum.accumulate(life), age + 1)
        if not np.array_equal(sources[row], 1_000_000 + stride * first + row):
            raise ValueError("Wrong donor age, seed, or replacement order")
    return signal, sources, lengths
