"""Replay pairs of lives from experiments 25B, 25C and 25E: the same birth, world and draws, two individuals side by side.

The pair is fixed by rule before the confirmation (docs/experiments/phase1-forgetting-execution.md, 14.8). d is one number per unit:
free     25B, G beside D: reducible error of G less that of D, whole life.
change   25C, G beside D: the same after the first lesson of a period in which the rule has turned round (column C3).
aware    25E, G beside I, both see whether they are certain: the same over the second half of life; the last 192 slots are shown.
usual: the unit whose d is nearest to the mean over all units. other: among the units whose d has the other sign than that mean, the one nearest to their own mean.

--collect makes the lives again from their seeds (JAX, GPU); every choice of the whole block must give the archived SHA-256, and the errors must
equal the record. The chosen lives are saved, and the pictures are drawn from that file alone.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from replay_forager import font, S
from replay_paid_cue import BG, CARD, INSET, TEXT, MUTED, GOLD, RED

W, H, SHOWN = 1080, 700, 192
GREEN, PLAIN, FAINT = "#5ae2bf", "#8a97a6", "#4c647b"
FILE = "replays.npz"
NAMES = dict(G="消した後の上達にも、点が付く個体（G）", D="消した分を、次の練習の点から引かれる個体（D）", I="消した瞬間に、失った分を引かれる個体（I）")
CASES = {
    "free-usual": ("free", ("G", "D"), "実験25B　練習・消す・休むを、毎回自由に選ぶ（二人の差が、平均にいちばん近い組）"),
    "free-other": ("free", ("G", "D"), "実験25B　平均とは逆になった組（その中で、平均的な差の組）"),
    "aware-usual": ("aware", ("G sees", "I sees"), "実験25E　自信の有無が自分で分かる個体の、一生の終わり（差が、平均にいちばん近い組）"),
    "change-usual": ("change", ("G", "D"), "実験25C　8枠ごとに、規則が半々で裏返る世界（差が、平均にいちばん近い組）"),
    "change-other": ("change", ("G", "D"), "実験25C　平均とは逆になった組（その中で、平均的な差の組）")}


def gap(u, part, pair):
    row = lambda what, n: [str(v) for v in u["names_"+what]].index(n)
    a, b = ((dict(free=lambda n: u["e"][:, row("e", n), 0], change=lambda n: u["branch_error"][:, row("branch_error", n), 1], aware=lambda n: u["e_late"][:, row("e_late", n), 0])[part])(n).astype(float)/2**14 for n in pair)
    return a-b


def choose(u, case):
    """Position of the unit, and how many units have d above, at and below zero."""
    part, pair, _ = CASES[case]
    d = gap(u, part, pair)
    among = np.arange(len(d)) if case.endswith("usual") else np.flatnonzero(d*np.sign(d.mean()) < 0)
    count = dict(units=len(d), mean=float(d.mean()), above=int((d > 0).sum()), zero=int((d == 0).sum()), below=int((d < 0).sum()))
    if not len(among):
        return None, count
    i = int(among[np.argmin(np.abs(d[among]-d[among].mean()))])
    return i, dict(count, unit=i, d=float(d[i]), seed=int(u["seed"][i]))


def collect(root, stage):
    import jax
    import exp25 as e
    jax.config.update("jax_default_matmul_precision", "highest")
    out, story = {}, {}
    for case, (part, pair, _) in CASES.items():
        folder = root/part/stage
        with np.load(folder/"units.npz") as f:
            u = {k: f[k] for k in f.files}
        i, story[case] = choose(u, case)
        if i is None:
            continue
        size, ways = e.BATCH[part], e.WAYS[part]()
        first, names = i//size*size, list(ways)
        seeds = u["seed"][first:first+size]
        z = e.draw(seeds, part)
        r, _, full = e.go(z, e.m.stack(list(ways.values())), True)
        lines = dict((int(v.split()[0]), v.split()[2]) for v in (folder/"digest.txt").read_text().splitlines()[1:])
        assert e.stamp(r) == lines[int(seeds[0])], "not the archived lives"
        j, two = i-first, [names.index(n) for n in pair]
        for c, n in zip(two, pair):
            for what in ("e", "e_late", "branch_error"):
                if "names_"+what in u and n in [str(v) for v in u["names_"+what]]:
                    kept = u[what][i, [str(v) for v in u["names_"+what]].index(n)]
                    assert np.array_equal(e.whole_parts(what, r[what][j, c]), kept), (case, n, what)
        on = slice(-SHOWN, None)
        turned = full["turned"][j, two]
        rule = z["rule"][j]*np.cumprod(np.where(turned, -1, 1), 1)
        which = full["which"][j, two].astype(int)
        chance = np.take_along_axis(full["chance"][j, two], which[..., None, None], 2)[:, :, 0]
        out.update({f"{case} {k}": v[:, on] for k, v in dict(g=r["g"][j, two], p=chance.astype(np.float32), which=which.astype(np.uint8), error=full["own"][j, two].astype(np.float32), mine=full["mine"][j, two].astype(np.float32),
                                                              point=full["point"][j, two].astype(np.float32), rule=rule.astype(np.int8), turned=turned.astype(np.uint8)).items()})
        story[case]["first_slot"] = r["g"].shape[-1]-SHOWN+1
    np.savez_compressed(root/f"{stage}-{FILE}", story=json.dumps(story), **out)
    print(json.dumps(story, ensure_ascii=False, indent=1))


def frame(x, q, case, told):
    part, pair, title = CASES[case]
    im = Image.new("RGB", (W*S, H*S), BG)
    d = ImageDraw.Draw(im)

    def label(a, b, s, size=15, color=TEXT, anchor="lm"):
        d.text((a*S, b*S), s, font=font(size), fill=color, anchor=anchor)
    start, step, periods = told["first_slot"], 372/SHOWN, part == "change"
    label(24, 32, title, 19)
    label(W-24, 32, f"{start+q-1:,} / {start+SHOWN-1:,} 枠", 17, GOLD, "rm")
    label(24, 62, f"組 {told['unit']}。同じ世界・見本・抽選用の乱数で、点の付け方を変えた。食事は共通。練習と消去にはそれぞれ費用がかかる", 13, MUTED)
    # One scale for both individuals and all frames. Include peaks on the full saved paths.
    top = max(1.3, np.ceil(float(x["error"].max()) * 2) / 2)
    most = max(1. if periods else .5, np.ceil(float(np.abs(x["point"]).max()) * 4) / 4)
    for c, n in enumerate(pair):
        a = 24+522*c
        x0 = a+120
        d.rounded_rectangle([a*S, 84*S, (a+510)*S, 664*S], 10*S, fill=CARD)
        label(a+18, 106, NAMES[n[0]], 16)
        g, point, error = (x[k][c] for k in ("g", "point", "error"))
        before = (x["mine"][c]-.8*x["rule"][c])**2
        X = lambda t: (x0+step*t)*S
        # what it did
        label(a+18, 132, "消すかどうか（8枠に一度）" if periods else "したこと", 11, MUTED)
        who = ((0, "残す", GREEN), (1, "消す", GOLD)) if periods else ((0, "練習", GREEN), (1, "消す", GOLD), (2, "休む", PLAIN))
        for k, name, color in who:
            y = 144+24*k
            label(a+18, y+10, name, 13, color)
            d.rectangle([x0*S, y*S, (x0+372)*S, (y+20)*S], fill=INSET)
            for t in range(q):
                if g[t//8*8 if periods else t] == k:
                    d.rectangle([X(t), y*S, max(X(t+1)-1, X(t)+1), (y+20)*S], fill=color)
        if periods:
            label(a+18, 203, "手がかり", 13, TEXT)
            for t in range(0, q, 8):
                off = x["which"][c, t]
                d.ellipse([X(t+4)-5*S, 198*S, X(t+4)+5*S, 208*S], fill=RED if off else FAINT)
            label(x0, 220, "赤＝覚えていることと合わない例が来た", 10, MUTED)

        if part == "aware":
            label(a+18, 224, "自信", 13, TEXT)
            d.rectangle([x0*S, 219*S, (x0+372)*S, 229*S], fill=INSET)
            for t in range(q):
                if x["which"][c, t]:
                    d.rectangle([X(t), 219*S, max(X(t+1)-1, X(t)+1), 229*S], fill="#83c4ff")

        def panel(text, y0, y1, low, high, marks):
            at = lambda t, v: (X(t), (y1-(y1-y0)*(min(max(v, low), high)-low)/(high-low))*S)
            label(a+18, y0-17, text, 12, MUTED)
            for v, s in marks:
                d.line([at(0, v), at(SHOWN, v)], fill=FAINT, width=S)
                label(x0-8, at(0, v)[1]/S, s, 11, MUTED, "rm")
            if periods:
                for t in np.flatnonzero(x["turned"][c]):
                    d.line([at(t, low), at(t, high)], fill="#7f6fb5", width=S)
            return at
        at = panel("選ぶ確率", 256, 340, 0, 1, ((0, "0%"), (.5, "50%"), (1, "100%")))
        if q > 1:
            for k, _, color in reversed(who):
                if periods:                                 # the chance is used at the opening only
                    d.line([v for t in range(0, q, 8) for v in (at(t, x["p"][c, t, k]), at(min(t+8, q), x["p"][c, t, k]))], fill=color, width=(3 if k == 1 else 2)*S)
                else:
                    d.line([at(t+.5, x["p"][c, t, k]) for t in range(q)], fill=color, width=(3 if k < 2 else 2)*S, joint="curve")
        at = panel("外れの大きさ（研究者だけが見る）", 392, 494, 0, top, ((0, "0"), (.64, "白紙 0.64"), (top, f"{top:g}")))
        if q > 1:
            d.line([at(t+.5, error[t]) for t in range(q)], fill=TEXT, width=3*S, joint="curve")
        for t in range(q):                                  # erasing what was known
            if g[t] == 1 and before[t] <= .1:
                h = at(t+.5, error[t])
                d.ellipse([h[0]-4*S, h[1]-4*S, h[0]+4*S, h[1]+4*S], fill=GOLD)
        at = panel("もらった点", 538, 618, -most, most, ((-most, f"−{most}"), (0, "0"), (most, f"+{most}")))
        for t in range(q):
            if point[t]:
                h, zero = at(t, float(point[t])), at(t, 0.)
                d.rectangle([X(t), min(h[1], zero[1]), max(X(t+1)-1, X(t)+1), max(h[1], zero[1])], fill=GREEN if point[t] > 0 else RED)
        n_, known = np.bincount(g[:q], minlength=3), int(((g[:q] == 1) & (before[:q] <= .1)).sum())
        did = f"消した {n_[1]}" if periods else f"練習 {n_[0]}　消した {n_[1]}　休み {n_[2]}"
        total = f"{point[:q].sum():+.2f}".replace("-", "−")
        label(a+18, 645, f"{did}（知っていたのに消した {known}）　点の合計 {total}", 13)
    label(24, 682, "金の丸＝消す直前の外れが0.10以下。"+("紫の縦線＝規則が裏返った所（本人は知らされない）。" if periods else "青い帯＝本人の予測の絶対値が0.5以上。" if part == "aware" else "")+"外れは観察用。上達の点は、本人が受け取った見本から計算する。", 12, MUTED)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def draw(root, stage, case, output, still=False):
    with np.load(root/f"{stage}-{FILE}") as f:
        told = json.loads(str(f["story"]))[case]
        x = {k.split(" ", 1)[1]: f[k] for k in f.files if k.startswith(case+" ")}
    print(case, told)
    if still:
        frame(x, SHOWN, case, told).save(output)
        return
    shown = [*range(4, SHOWN, 4), SHOWN]
    palette = frame(x, SHOWN, case, told).quantize(96, dither=Image.Dither.NONE)       # one palette for every frame
    frames = [frame(x, q, case, told).quantize(palette=palette, dither=Image.Dither.NONE) for q in shown]
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=[700]+[150]*(len(shown)-2)+[4500], loop=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="folder with free, change and aware")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--stage", default="confirm")
    parser.add_argument("--collect", action="store_true", help="make the chosen lives again and save them")
    parser.add_argument("--example", choices=tuple(CASES))
    parser.add_argument("--still", action="store_true", help="the last frame only")
    parser.add_argument("--dry-run", action="store_true", help="only tell which units fit")
    o = parser.parse_args()
    if o.dry_run:
        for name, (part, *_) in CASES.items():
            with np.load(o.root/part/o.stage/"units.npz") as f:
                print(name, choose({k: f[k] for k in f.files}, name)[1])
    elif o.collect:
        collect(o.root, o.stage)
    else:
        draw(o.root, o.stage, o.example, o.output, o.still)
