"""Verify Exp 26 from the published archive. Graphs and replays read only saved arrays."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fluctlight import settlement_stats as st

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "docs/results/settlement/confirm"
INK, MUTED = "#172f40", "#536a79"
NAVY, TEAL, GOLD = "#49569d", "#007b70", "#b46614"
FONT = "/mnt/c/Windows/Fonts/meiryob.ttc"


def load(path):
    with np.load(path) as f:
        return {k: a for k, a in f.items()}


def audit_archive(u):
    """Regenerate only the example streams. No action sampling or GPU."""
    peak = {k: 0. for k in ("E", "q", "point", "pr", "theta")}
    for start in range(0, len(u["seed"]), 256):
        part = slice(start, start+256)
        seeds = u["seed"][part]
        def marks(purpose, shape):
            return np.array([np.where(np.random.default_rng([int(s), purpose]).random(shape) < .1, -1, 1)
                             for s in seeds])
        rule = np.array([2*np.random.default_rng([int(s), 0]).integers(2)-1 for s in seeds])
        np.testing.assert_array_equal(u["rule"][part], rule)
        z = dict(rule=rule, early=marks(1, 8), v=marks(2, (192, 1)), z=marks(3, 192),
                 noise=np.zeros((len(seeds), 192, 3)))
        g = u["g"][part]
        r = st.reference(z, g)
        for k, saved, rebuilt in (
                ("E", u["E"][part], r["e"].mean(-1)),
                ("point", u["points"][part], r["point"]),
                ("q", u["q"][part], r["q"]),
                ("theta", u["theta"][part], r["theta"][:, :2]),
                ("pr", u["chance"][part], r["pr"][:, :2])):
            diff = float(np.max(np.abs(saved-rebuilt)))
            st.require(diff <= 4e-5, k)
            peak[k] = max(diff, peak[k])
        np.testing.assert_array_equal(u["stock"][part], 8.-(g != 2).sum(2)/64)
        for k, samples in (("early", z["early"]), ("unseen", marks(10, 64))):
            targets = rule[:, None]*samples
            loss = ((r["theta"][:, :, -1, None]-targets[:, None, :])**2).mean(-1)
            np.testing.assert_allclose(loss, u[k][part], atol=4e-5, rtol=0)
    return peak


def recount(u, summary, ev):
    g, s = u["g"], u["seed"]
    np.testing.assert_array_equal(s, 302_000_000+np.arange(8192))
    np.testing.assert_array_equal(g[:, 3], g[:, 4])
    np.testing.assert_array_equal(u["points"][:, 3], u["points"][:, 4])
    np.testing.assert_array_equal(u["names"], st.NAMES)
    masks = np.where(u["theta"] == 0, 1, 0)
    last = (masks == 0) * np.arange(1, 193)
    tail = 192-np.max(last, 2)
    E = (u["theta"].astype(float)-.8*u["rule"][:, None, None])**2
    np.testing.assert_allclose(E, u["error"], rtol=0, atol=4e-5)
    for key, value in [("blank", masks.sum(2)), ("middle", masks.sum(2)-tail),
                       ("terminal", tail), ("lessons", (g[:, :2] == 0).sum(2))]:
        np.testing.assert_array_equal(value, u[key][:, :2])
    p = np.nonzero(u["q"][:, :2])
    for key, idx in zip(("unit", "way", "slot"), p):
        np.testing.assert_array_equal(idx, ev[key])
    np.testing.assert_array_equal(u["q"][p], ev["q"])
    np.testing.assert_allclose(ev["ordinary"][:, 1], ev["adjusted"][:, 1], atol=5e-6, rtol=0)
    assert np.max(ev["odds_gap"]) <= 2e-5
    for k, values in summary["means"].items():
        np.testing.assert_allclose(u[k].mean(0, dtype=float), values, atol=1e-10)
    x = st.differences(u)
    np.testing.assert_array_equal(x, u["x"])
    observed = st.table(x)
    for check, original in zip(observed, summary["table"], strict=True):
        for k in check:
            if isinstance(check[k], str):
                assert check[k] == original[k]
            else:
                np.testing.assert_allclose(check[k], original[k], rtol=0, atol=1e-10)
    return x[:, 0]


def select(d):
    idx = dict(usual=int(np.argmin(abs(d-d.mean()))))
    opp = np.flatnonzero(d*d.mean() < 0)
    if len(opp):
        idx["reverse"] = int(opp[np.argmin(abs(d[opp]-np.median(d[opp])))])
    return idx


def series(u):
    E = u["error"].astype(float)
    P = u["chance"].astype(float)
    B = (u["theta"] == 0).astype(float)
    return E, P, B


def details(u, out, idx):
    with (out/"by48.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["first", "last", "way", "E", "pP", "blank_fraction", "P_count", "X_count"])
        for start in range(0, 192, 48):
            for j, name in enumerate(st.NAMES[:2]):
                g = u["g"][:, j, start:start+48]
                writer.writerow([start+1, start+48, name,
                    *[a[:, j, start:start+48].mean() for a in series(u)],
                    (g == 0).sum(1).mean(), (g == 1).sum(1).mean()])
    more = {}
    for k in ["erases", "terminal", "open", "nonblank", "unseen", "lost", "rounds", "regained",
              "early", "stock", "unpaid", "paid", "n_paid"]:
        d = u[k][:, 0].astype(float)-u[k][:, 1]
        more[k] = {"L-Lp": float(d.mean()), "sd": float(d.std(ddof=1)), "pos": int((d>0).sum()),
                   "neg": int((d<0).sum()), "zero": int((d==0).sum())}
    report = dict(examples={k: dict(unit=i, seed=int(u["seed"][i]), delta=float(u["x"][i, 0])) for k, i in idx.items()},
                  descriptive=more)
    (out/"examples.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


def posthoc(u, ev):
    """Descriptive only. Each world contributes its first non-zero settlement."""
    def describe(a):
        return dict(mean=float(a.mean()), sd=float(a.std(ddof=1)), n=len(a),
                    positive=int((a > 0).sum()), negative=int((a < 0).sum()), ties=int((a == 0).sum()))
    first = []
    for j in (0, 1):
        subset = np.flatnonzero(ev["way"] == j)
        first.append(subset[np.unique(ev["unit"][subset], return_index=True)[1]])
    for key in ("unit", "slot", "ordinary", "adjusted", "q"):
        np.testing.assert_array_equal(ev[key][first[0]], ev[key][first[1]])
    i = first[0]
    effect = ev["adjusted"][i, 0].astype(float)-ev["ordinary"][i, 0]
    return dict(first_delta_pP=describe(effect), L_minus_I=describe(u["E"][:, 0]-u["E"][:, 2]),
                Lp_minus_I=describe(u["E"][:, 1]-u["E"][:, 2]),
                more_lessons_but_worse=int(((u["x"][:, 1] > 0) & (u["x"][:, 0] < 0)).sum()))

def compare_plot(u, out):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager as fm, pyplot as plt
    fm.fontManager.addfont(FONT)
    plt.rcParams.update({"font.family": fm.FontProperties(fname=FONT).get_name(), "axes.unicode_minus": False,
                         "font.size": 12, "text.color": INK, "axes.edgecolor": "#ccd6df",
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.right": False, "axes.spines.top": False})
    fig = plt.figure(figsize=(14, 8.3), dpi=120, facecolor="#f5f7fa")
    fig.text(.052, .938, "実験26     消去の損益を練習と休みの選択にどう反映するか", fontsize=21)
    fig.text(.052, .88, "8,192組の平均    /    各点は12枠の平均。横軸は一生の経過（枠）", color=MUTED)
    for x, name, col in ((.674, "L   通常の精算", NAVY), (.826, "L′   補正あり", TEAL)):
        fig.text(x, .88, name, color=col, fontsize=14)
    for j, (a, title, limits, factor) in enumerate(zip(series(u),
            ("予測の外れ", "練習を選ぶ確率（%）", "白紙だった割合（%）"),
            ((.29, .51), (28, 62), (26, 56)), (1., 100., 100.))):
        x = .061 + j*.321
        fig.text(x, .80, title, fontsize=15)
        ax = fig.add_axes([x, .54, .27, .22])
        for k, col in enumerate([NAVY, TEAL]):
            y = a[:, k].reshape(len(a), 16, 12).mean((0, 2))*factor
            ax.plot(np.arange(12, 193, 12), y, color=col, lw=2.6, marker="o" if k else "s", ms=4.5)
        ax.set(xlim=(4, 200), xticks=[12, 48, 96, 144, 192], ylim=limits)
        ax.grid(axis="y", color="#ebeff3")
    fig.text(.061, .407, "予測の外れの差は、組によって逆転する", fontsize=15)
    a = fig.add_axes([.081, .133, .39, .216])
    d = u["x"][:, 0]
    bins = np.arange(-.30, .301, .01).round(2)
    assert d.min() >= bins[0] and d.max() <= bins[-1]
    counts, _ = np.histogram(d[d != 0], bins)
    a.bar(bins[:-1], counts, width=.0094, align="edge", color=np.where(bins[:-1] < 0, GOLD, TEAL))
    a.set_xlim(min(-.12, d.min()-.01), max(.20, d.max()+.01))
    a.set_ylabel("組数")
    a.axvline(0, color=INK, lw=1)
    a.set_xlabel("← 補正で悪化　　　　L − L′　　　　補正で改善 →")
    fig.text(.545, .407, "一生の平均・回数", fontsize=15)
    fig.text(.791, .407, "L", color=NAVY, fontsize=14, ha="right")
    fig.text(.908, .407, "L′", color=TEAL, fontsize=14, ha="right")
    for i, (key, label, form) in enumerate([("E", "外れ（小さい方が良い）", ".4f"), ("lessons", "練習した回数", ".2f"),
            ("erases", "消した回数", ".2f"), ("blank", "白紙の合計枠数", ".2f"), ("open", "最後まで白紙の組", ".1%")]):
        y = .345 - i*.052
        fig.text(.545, y, label, fontsize=12)
        for j, (x, color) in enumerate([(.791, NAVY), (.908, TEAL)]):
            fig.text(x, y, format(u[key][:, j].mean(), form), color=color, ha="right", fontsize=13)
    fig.text(.545, .053, f"改善 {(d>0).sum():,}組　 同値 {(d==0).sum():,}組　 悪化 {(d<0).sum():,}組", color=MUTED)
    fig.savefig(out/"comparison.png")
    plt.close(fig)


def replay(u, out, key, i):
    fonts = {n: ImageFont.truetype(FONT, n) for n in (14, 16, 18, 20, 23)}
    frames = []
    g = u["g"][i, :2]
    blank = u["theta"][i] == 0
    title = "平均差に近い組" if key == "usual" else "補正で悪化した組の中央値に近い例"
    word = ("練習", "消去", "休み")
    for t in [1, *range(2, 193, 2)]:
        img = Image.new("RGB", (960, 468), "#f5f7fa")
        d = ImageDraw.Draw(img)
        def text(x, y, s, n=16, color=INK, anchor="lm"):
            d.text((x, y), s, fill=color, font=fonts[n], anchor=anchor)
        text(26, 29, "実験26　"+title, 23)
        text(930, 29, f"{t:3} / 192 枠", 20, MUTED, "rm")
        text(26, 66, "折れ線は予測の外れ（低いほど正確）　黄色の帯は白紙　点線は白紙の外れ 0.64", 16, MUTED)
        for j, (label, col) in enumerate([("L   通常の精算", NAVY), ("L′   補正あり", TEAL)]):
            top = 92 + j*161
            d.rounded_rectangle((20, top, 940, top+148), 9, fill="white")
            text(36, top+22, label, 18, col)
            text(36, top+58, f"現在　{word[g[j, t-1]]}", 16)
            text(36, top+91, f"練習　{(g[j,:t]==0).sum():3} 回", 16)
            text(36, top+121, f"白紙　{blank[j,:t].sum():3} 枠", 16)
            values = u["error"][i, j, :t]
            text(925, top+22, f"ここまでの平均の外れ   {values.mean():.4f}", 16, col, "rm")
            x0, x1 = 196, 923
            # Common vertical scale across arms and frames. All possible errors <= 3.24.
            high = max(1., np.ceil(u["error"][i].max()*2)/2)
            y = lambda e: top+117-75*e/high
            for v in (0, high):
                text(187, y(v), f"{v:g}", 14, MUTED, "rm")
                d.line((x0, y(v), x1, y(v)), fill="#e6ecf2")
            for x in range(x0, x1, 10):
                d.line((x, y(.64), x+5, y(.64)), fill="#b9ae9f")
            pos = lambda k: x0+(x1-x0)*k/192
            for k in np.flatnonzero(blank[j, :t]):
                d.rectangle((pos(k), top+124, pos(k+1), top+136), fill="#e5b65c")
            pts = [(pos(k+.5), y(v)) for k, v in enumerate(values)]
            if len(pts)>1:
                d.line(pts, fill=col, width=2)
            x, y_ = pts[-1]
            d.ellipse((x-3, y_-3, x+3, y_+3), fill=col)
            d.line((pos(t), top+39, pos(t), top+137), fill=MUTED)
        text(25, 435, f"世界の種 {u['seed'][i]}　　同じ見本・行動乱数を使った二つの一生。全組の判定は比較図を参照。", 16, MUTED)
        frames.append(img.convert("P", palette=Image.Palette.ADAPTIVE, colors=96))
    frames[0].save(out/(key+".gif"), save_all=True, append_images=frames[1:], loop=0,
                   optimize=False, duration=[105]*(len(frames)-1)+[2400], disposal=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--draw", type=Path)
    p.add_argument("--audit", type=Path, help="write archive and descriptive checks to this file")
    args = p.parse_args()
    root = DEFAULT.parent/"smoke" if args.dry_run else DEFAULT
    u = load(root/"units.npz")
    if args.dry_run:
        g = u["g"][:2, :, :2]
        print("two slots", st.blanks(g)[0].shape, "CPU only, peak VRAM 0 MiB")
        return
    info = json.loads((root/"summary.json").read_text())
    ev = load(root/"payments.npz")
    d = recount(u, info, ev)
    chosen = select(d)
    print("Recount OK", info["exp_id"], chosen)
    if args.audit:
        audit = dict(exp_id=info["exp_id"], max_abs=audit_archive(u), posthoc=posthoc(u, ev))
        args.audit.write_text(json.dumps(audit, indent=2)+"\n")
        print(audit)
    if args.draw:
        args.draw.mkdir(exist_ok=True, parents=True)
        print(details(u, args.draw, chosen))
        compare_plot(u, args.draw)
        for key, i in chosen.items():
            replay(u, args.draw, key, i)


if __name__ == "__main__":
    main()
