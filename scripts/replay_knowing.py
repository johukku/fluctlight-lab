"""Replay pairs of lives from experiments 24 and 24C to 24E: the same birth, world and draws, two individuals side by side.

The pair is fixed by rule before the confirmation: the first unit in order of seed that fits (docs/experiments/phase1-knowing-execution.md, sections 10 and 13).
twins    24: each of the two pays for the side it did not know at birth at least 4 times more often than for the other, choices 1-48.
luck     24: different sides known, and still both pay for the same side at least 8 times more often.
returned 24C, strength 2, fading habits, new marks on the known side from choice 129: at least 8 more visits to the unknown side in 1-48, and to the renewed side in 129-176.
noticed  24C, strength 2, fading, the known rule turned round at choice 129, own progress beside a count table: the unit whose difference in error
         at that side after 192 choices is nearest to the mean over all units. The count is of units in which own progress ends with less error.
fooled   24E: 72 or more of the choices 97-192 go to the place whose rule keeps turning round.
stuck    24D, strength 2, changing world: ends with more than 60% on coin tosses.

--collect makes the lives again from their seeds (JAX, GPU); every choice of the whole block must give the archived SHA-256, and the numbers of
visits must equal the record. The chosen lives are saved, and the pictures are drawn from that file alone.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from replay_forager import font, S
from replay_paid_cue import BG, CARD, INSET, TEXT, MUTED, GOLD

W, H = 1080, 700
GREEN, PURPLE, PLAIN = "#5ae2bf", "#b79cf0", "#8a97a6"
FILE = "replays.npz"
CASES = dict(
    twins=("plain", ("own|L", "own|R"), "実験24　双子：先に学んだ側だけが違う", ("左を先に学んだ子", "右を先に学んだ子")),
    luck=("plain", ("own|L", "own|R"), "実験24　外れた例：習ったことが違うのに、二人とも同じ側へ通った双子", ("左を先に学んだ子", "右を先に学んだ子")),
    returned=("fade", ("2 fades new|L", "2 lasts new|L"), "実験24C　離れて、戻る：129回目に、知っていた側へ新しい題材が来る", ("癖が薄れる個体", "癖が残る個体")),
    noticed=("fade", ("2 fades flip|L", "2 fades table flip|L"), "実験24C　覚えた規則が129回目に裏返った", ("自分の上達で払う個体", "回数を数えて払う個体")),
    fooled=("turning", ("0.5 lasts 1/16", "0 lasts 1/16"), "実験24E　通い続けた例：右の場所は、規則が裏返り続ける", ("好奇心あり", "好奇心なし")),
    stuck=("strength", ("changing 0.0 2", "changing 0.01 2"), "実験24D　外れた例：強い好奇心が、硬貨の前で固まった", ("癖が残る個体", "癖が薄れる個体")))


def choose(u, case):
    part, pair, *_ = CASES[case]
    names = {k: {str(v): i for i, v in enumerate(u["names_"+k])} for k in ("looks", "last") if k in u}
    window = {str(v): i for i, v in enumerate(u["windows"])}
    more = lambda life, w, a, b: u["looks"][:, names["looks"][life], window[w], a].astype(int)-u["looks"][:, names["looks"][life], window[w], b]
    if case == "twins":
        fit = (more(pair[0], "1-48", 1, 0) >= 4) & (more(pair[1], "1-48", 0, 1) >= 4)
    elif case == "luck":
        x, y = (more(k, "1-48", 1, 0) for k in pair)
        fit = ((x >= 8) & (y >= 8)) | ((x <= -8) & (y <= -8))
    elif case == "returned":
        fit = (more(pair[0], "1-48", 1, 0) >= 8) & (more(pair[0], "129-176", 0, 1) >= 8)
    elif case == "noticed":
        at = {str(v): i for i, v in enumerate(u["names_at"])}
        own, count = (u["at"][:, at[k], [str(v) for v in u["at_learners"]].index("self"), [str(v) for v in u["marks"]].index("192"), 0].astype(float) for k in pair)
        d = count-own
        return np.argsort(np.abs(d-d.mean()), kind="stable")[:1], int((d > 0).sum()), len(d)
    elif case == "fooled":
        fit = u["looks"][:, names["looks"][pair[0]], window["97-192"], 1] >= 72
    else:
        fit = u["last"][:, names["last"][pair[0]], 2] > .6*65535
    return np.flatnonzero(fit), int(fit.sum()), len(fit)


def collect(root, stage):
    """All six pairs, made again from their seeds and compared with the record."""
    import jax
    import exp24 as e
    jax.config.update("jax_default_matmul_precision", "highest")
    out, story = {}, {}
    for case, (part, pair, *_) in CASES.items():
        folder = root/part/stage
        with np.load(folder/"units.npz") as f:
            u = {k: f[k] for k in f.files}
        hits, count, total = choose(u, case)
        story[case] = dict(units=total, fit=count)
        if not len(hits):
            continue
        i = int(hits[0])
        first, ways = i//e.BATCH*e.BATCH, e.WAYS[part]()
        names, seeds = list(ways), u["seed"][first:first+e.BATCH]
        z = e.draw(seeds)
        r = e.go(z, e.m.stack(list(ways.values())), e.pairs(part, names), names)[0]
        lines = dict((int(v.split()[0]), v.split()[2]) for v in (folder/"digest.txt").read_text().splitlines()[1:])
        assert e.stamp(r) == lines[int(seeds[0])], "not the archived lives"
        two = [names.index(k) for k in pair]
        one = {k: v[i-first:i-first+1] for k, v in z.items()}
        r2, _, full = e.go(one, e.m.stack([ways[k] for k in pair]), [(pair[0], pair[0], 0)], list(pair), True)
        assert np.array_equal(r2["g"][0], r["g"][i-first, two])
        if "looks" in u:
            at = {str(v): j for j, v in enumerate(u["names_looks"])}
            for c, k in enumerate(pair):
                if k in at:
                    for j, w in enumerate(u["windows"]):
                        a, b = e.m.WINDOWS[str(w)]
                        assert np.array_equal(np.bincount(r2["g"][0, c, a:b], minlength=4)[:3], u["looks"][i, at[k], j]), (k, w)
        true = [e.m.schedule({n: np.asarray(v) for n, v in ways[k].items()}, {n: v[0] for n, v in one.items()}) for k in pair]
        out.update({f"{case} {k}": v for k, v in dict(unit=i, seed=int(u["seed"][i]), g=r2["g"][0], p=full["p"][0].astype(np.float32), wrong=full["wrong"][0][:, :, 0].astype(np.float32),
                                                       topic=np.stack([np.asarray(t[0]) for t in true]).astype(np.int8), turned=np.stack([np.broadcast_to(np.asarray(t[1]), (192, 2)) for t in true]).astype(np.int8)).items()})
        story[case].update(unit=i, seed=int(u["seed"][i]))
    np.savez_compressed(root/f"{stage}-{FILE}", story=json.dumps(story), **out)
    print(json.dumps(story, ensure_ascii=False))


def roles(case, c):
    """Names and colours of L, R, coin tosses and not looking, for the left or the right card."""
    first, new = (GOLD, "先に学んだ"), (GREEN, "未習だった")
    if case in ("twins", "luck"):
        l, r = (first, new) if c == 0 else (new, first)
    elif case in ("returned", "noticed"):
        l, r = first, new
    elif case == "fooled":
        l, r = (GREEN, "規則が続く"), (GOLD, "裏返り続ける")
    else:
        l, r = (GREEN, "規則がある"), (GOLD, "規則がある")
    return (("左", *l), ("右", *r), ("硬貨", PURPLE, "学べない"), ("払わない", PLAIN, ""))


def frame(x, q, case):
    *_, title, names = CASES[case]
    im = Image.new("RGB", (W*S, H*S), BG)
    d = ImageDraw.Draw(im)

    def label(a, b, s, size=15, color=TEXT, anchor="lm"):
        d.text((a*S, b*S), s, font=font(size), fill=color, anchor=anchor)
    label(24, 32, title, 20)
    label(W-24, 32, f"{q:03d} / 192 回", 18, GOLD, "rm")
    label(24, 64, f"組 {int(x['unit'])}。世界・見本・選び方の乱数は同じ。違うのは、下の見出しに書いたことだけ。食べ物は、どこを選んでも同じ", 14, MUTED)
    step, top = 372/192, 2.6 if case in ("noticed", "fooled") else 1.3
    for c in (0, 1):
        a, who = 24+522*c, roles(case, c)
        d.rounded_rectangle([a*S, 84*S, (a+510)*S, 664*S], 10*S, fill=CARD)
        label(a+18, 108, names[c], 17, TEXT)
        label(a+18, 134, "どこへ払ったか", 12, MUTED)
        x0 = a+120
        g = x["g"][c]
        moved = [t for t in range(1, 192) if (x["topic"][c, t] != x["topic"][c, t-1]).any() or (case != "fooled" and (x["turned"][c, t] != x["turned"][c, t-1]).any())]
        for k, (place, color, what) in enumerate(who):
            y = 148+30*k
            label(a+18, y+12, place, 14, color)
            if what:
                label(a+50 if k < 2 else a+58, y+12, what, 11, MUTED)
            d.rectangle([x0*S, y*S, (x0+372)*S, (y+24)*S], fill=INSET)
            for t in range(q):
                if g[t] == k:
                    d.rectangle([(x0+step*t)*S, y*S, max((x0+step*(t+1))*S-1, (x0+step*t)*S+1), (y+24)*S], fill=color)
        if case == "fooled":                                     # the days on which the rule of the right place is turned round
            for t in range(192):
                if x["turned"][c, t, 1] < 0:
                    d.rectangle([(x0+step*t)*S, 203*S, (x0+step*(t+1))*S, 206*S], fill="#ff9d90")

        def at(t, v, high, y0, y1):
            return (x0+step*t)*S, (y1-(y1-y0)*min(max(v, 0), high)/high)*S
        for text, y0, y1, high, marks in (("選ぶ確率", 292, 442, 1., ((0, "0%"), (.25, "25%"), (.5, "50%"), (1, "100%"))),
                                          ("外れの大きさ", 482, 622, top, ((0, "0"), (.64, "0.64")))):
            label(a+18, y0-10, text, 12, MUTED)
            for v, s in marks:
                d.line([at(0, v, high, y0, y1), at(192, v, high, y0, y1)], fill="#4c647b" if v in (.25, .64) else INSET, width=S)
                label(x0-8, at(0, v, high, y0, y1)[1]/S, s, 11, MUTED, "rm")
            for t in moved:
                d.line([at(t, 0, high, y0, y1), at(t, high, high, y0, y1)], fill="#4c647b", width=S)
        label(a+18, 498, "（0.64＝何も", 10, MUTED)
        label(a+18, 512, "　知らない）", 10, MUTED)
        for k in (3, 2, 1, 0):
            if q > 1:
                d.line([at(t+.5, x["p"][c, t, k], 1., 292, 442) for t in range(q)], fill=who[k][1], width=(3 if k < 3 else 2)*S, joint="curve")
        for k in (1, 0):
            if q > 1:
                d.line([at(t+.5, x["wrong"][c, t, k], top, 482, 622) for t in range(q)], fill=who[k][1], width=3*S, joint="curve")
        n = np.bincount(g[:q], minlength=4)
        label(a+18, 646, f"払った回数　左 {n[0]}　右 {n[1]}　硬貨 {n[2]}　／　払わない {n[3]}", 13)
    label(24, 682, "縦線＝世界が変わった回"+("。左右の帯の下の赤い線＝裏返っている間" if case == "fooled" else "")+"。外れは研究者だけが見る採点で、本人は見ていない。", 12, MUTED)
    return im.resize((W, H), Image.Resampling.LANCZOS)


def draw(root, stage, case, output, still=False):
    with np.load(root/f"{stage}-{FILE}") as f:
        story = json.loads(str(f["story"]))[case]
        x = {k.split(" ", 1)[1]: f[k] for k in f.files if k.startswith(case+" ")}
    print(case, story, "visits", [np.bincount(v, minlength=4).tolist() for v in x["g"]])
    if still:
        frame(x, 192, case).save(output)
        return
    shown = [*range(4, 192, 4), 192]
    palette = frame(x, 192, case).quantize(96, dither=Image.Dither.NONE)       # one palette for every frame
    frames = [frame(x, q, case).quantize(palette=palette, dither=Image.Dither.NONE) for q in shown]
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=[700]+[150]*(len(shown)-2)+[4500], loop=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="folder with plain, fade, strength and turning")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--stage", default="confirm")
    parser.add_argument("--collect", action="store_true", help="make the chosen lives again and save them")
    parser.add_argument("--example", choices=tuple(CASES))
    parser.add_argument("--still", action="store_true", help="the last frame only")
    parser.add_argument("--dry-run", action="store_true", help="only count the pairs that fit")
    o = parser.parse_args()
    if o.dry_run:
        for name, (part, *_) in CASES.items():
            with np.load(o.root/part/o.stage/"units.npz") as f:
                hits, count, total = choose({k: f[k] for k in f.files}, name)
            print(name, count, "of", total, "first", hits[:3].tolist())
    elif o.collect:
        collect(o.root, o.stage)
    else:
        draw(o.root, o.stage, o.example, o.output, o.still)
