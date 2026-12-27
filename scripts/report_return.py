"""Archive-only audit and graphics for Exp 27. No JAX, no choice sampling."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from fluctlight import return_stats as st
from fluctlight.return_audit import PARTS, STAGES, replay, require
from fluctlight.return_check import verify

ROOT = Path(__file__).resolve().parents[1] / "docs/results/return/confirm"
ARMS = ("off", "all", "visual", "body")


def read(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def stats(x):
    x = np.asarray(x, float)
    return {
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)),
        "positive": int((x > 0).sum()),
        "zero": int((x == 0).sum()),
        "negative": int((x < 0).sum()),
    }


def describe(x):
    a = np.asarray(x, float)
    return {
        **{name: stats(a[:, j]) for j, name in enumerate(ARMS)},
        "all-off": stats(a[:, 1] - a[:, 0]),
        "all-visual": stats(a[:, 1] - a[:, 2]),
        "body-off": stats(a[:, 3] - a[:, 0]),
        "visual-off": stats(a[:, 2] - a[:, 0]),
        "interaction": stats(a[:, 1] - a[:, 2] - a[:, 3] + a[:, 0]),
    }


def audit(root, summary, u, z):
    n = summary["units"]
    require(summary["status"] == "ok" and summary["stage"] == "confirm", "need finished confirmation")
    np.testing.assert_array_equal(u["seed"], np.arange(n) + summary["seed_base"])
    np.testing.assert_array_equal(z["seed"], u["seed"])
    check = verify(z)
    np.testing.assert_array_equal(check.pop("counts"), u["counts"])
    primary = st.assess(z)
    require(primary == summary["primary"], "different primary decision")
    for k, v in st.primary_rows(z).items():
        np.testing.assert_array_equal(v, u[k])
    report = {
        "exp_id": summary["exp_id"],
        "git_commit": summary["git_commit"],
        "primary": primary,
        "independent": check,
        "windows": {},
        "metrics": {},
    }
    m = report["metrics"]
    a = z["action"]
    active = a >= 0
    m["R"] = describe(u["counts"])
    m["opportunities"] = describe(u["opportunities"])
    m["R_life"] = describe(st.crossings(z["y"], z["x"], a)[1])
    report["rates"] = {}
    for j, name in enumerate(ARMS):
        den = u["opportunities"][:, j]
        num = u["counts"][:, j]
        use = den > 0
        report["rates"][name] = {
            "pooled": float(num.sum() / den.sum()),
            "missing": int((~use).sum()),
            "per_world": stats(num[use] / den[use]),
        }
    diff = a[:, 1] != a[:, 0]
    first = np.where(diff.any(1), diff.argmax(1) + 1, 0)
    report["first_action_difference"] = np.bincount(first, minlength=97).tolist()
    report["difference_histogram"] = {
        str(x): int((u["difference"] == x).sum()) for x in np.unique(u["difference"])
    }
    report["first_reward_by13"] = int((z["delivered"][:, 1, :13] != 0).any(1).sum())
    report["first_by14"] = int(diff[:, :14].any(1).sum())
    report["ever_different"] = int(diff.any(1).sum())
    report["same_count_changed_path"] = int(((u["difference"] == 0) & diff[:, :14].any(1)).sum())
    for t, title in [(14, "14"), (96, "life")]:
        for key, arr in {
            "eat": z["eaten"],
            "eat_choices": a == 4,
            "steps": active,
            "stationary": active
            & (np.diff(z["x"], prepend=8, axis=2) == 0)
            & (np.diff(z["y"], prepend=8, axis=2) == 0),
            "paid": z["delivered"],
            "progress": z["progress"],
            "clips": z["clipped"],
        }.items():
            m[title + "_" + key] = describe(arr[:, :, :t].sum(2, dtype=float))
        for key in ("alive", "baseline"):
            m[title + "_" + key] = describe(z[key][:, :, t - 1])
        m[title + "_energy"] = describe(z["body"][:, :, t - 1] + z["reserve"][:, :, t - 1])
    m["R_by7"] = describe(st.crossings(z["y"][:, :, :7], z["x"][:, :, :7], a[:, :, :7])[1])
    p = u["probes"]
    m["probe_mse"] = describe(((p - [1, 0, 0, 1]) ** 2).mean(2))
    rr, rl, lr, ll = p.transpose(2, 0, 1)
    m["both"] = describe((rr > rl) & (ll > lr))
    m["four"] = describe((rr > rl) & (ll > lr) & (rr > lr) & (ll > rl))
    for j, period in enumerate(STAGES):
        w = {part: describe(u["parts"][:, :, j, k]) for k, part in enumerate(PARTS)}
        w["same_cells"] = describe(u["same_cells"][:, :, j])
        report["windows"][period] = w
    d = u["difference"]
    chosen = dict(typical=int(np.argmin(abs(d - d.mean()))), extreme=int(np.argmax(abs(d))))
    require(chosen == summary["examples"], "example selection")
    report["examples"] = {
        k: {"index": v, "seed": int(u["seed"][v]), "R": u["counts"][v].tolist(), "first": int(first[v])}
        for k, v in chosen.items()
    }
    return report


INK = "#152d41"
TEAL = "#007765"
GOLD = "#b35829"
SLATE = "#506679"
LIGHT = "#e4ebed"
PAPER = "#f6f8f6"
FONTDIR = Path("/mnt/c/Windows/Fonts")


def label(d, xy, s, size=21, color=INK, bold=False, anchor="lm"):
    font = ImageFont.truetype(str(FONTDIR / ("meiryob.ttc" if bold else "meiryo.ttc")), size)
    d.text(xy, str(s), font=font, fill=color, anchor=anchor)


def draw(out, report, z, u):
    p = report["primary"]
    pic = Image.new("RGB", (1260, 794), PAPER)
    d = ImageDraw.Draw(pic)
    d.rectangle((0, 0, 1260, 126), fill=INK)
    label(
        d,
        (50, 34),
        f"FLUCTLIGHT LAB     /     27      自由歩行     •     {p['n']:,} 世界",
        19,
        "#99ded1",
        True,
    )
    label(d, (48, 84), "上達の点を渡しても、最初の14手での往復数の差は小さかった", 32, "white", True)
    arms = ["点なし", "全体", "餌・壁", "身体・貯蔵"]
    label(d, (50, 172), "同じ二マスを A → B → A → B と進んだ回数", 23, INK, True)
    label(d, (50, 209), "1世界あたりの平均　｜　静止と摂食を除く", 18, SLATE)
    for j, k in enumerate(arms):
        avg = u["counts"][:, j].mean()
        y = 265 + 56 * j
        color = [SLATE, TEAL, "#5488a2", "#946637"][j]
        label(d, (50, y), k, 20, INK, j == 1)
        d.rectangle((180, y - 11, 180 + avg * 1340, y + 11), fill=color)
        label(d, (592, y), f"{avg:.5f}", 20, color, True, "rm")
    d.line((180, 466, 515, 466), fill=SLATE, width=2)
    for i in range(6):
        x = 180 + 67 * i
        d.line((x, 466, x, 472), fill=SLATE, width=2)
        label(d, (x, 490), f"{0.05 * i:.2f}", 15, SLATE, False, "mm")
    d.line((635, 160, 635, 512), fill=LIGHT, width=3)
    label(d, (675, 172), "全体 − 点なし　｜　95%区間", 23, INK, True)
    label(d, (675, 209), "薄緑は事前に設定した範囲（±0.02回）", 18, SLATE)
    xof = lambda v: 960 + int(10200 * v)
    d.rectangle((xof(-0.02), 249, xof(0.02), 417), fill="#d8efe9")
    d.line((960, 249, 960, 417), fill="#8ea8a9", width=2)
    for j, (tag, key) in enumerate([("正規近似", "normal"), ("世界の再抽出", "bootstrap")]):
        y = 286 + 83 * j
        left, right = p[key]
        label(d, (674, y), tag, 17)
        d.line((xof(left), y, xof(right), y), width=6, fill=TEAL)
        for val in (left, right):
            d.line((xof(val), y - 9, xof(val), y + 9), width=3, fill=TEAL)
        d.ellipse((xof(p["mean"]) - 7, y - 7, xof(p["mean"]) + 7, y + 7), fill=INK)
        label(d, (960, y + 26), f"{left:+.5f}  ～  {right:+.5f}", 16, INK, False, "mm")
    for v in (-0.02, 0.0, 0.02):
        label(d, (xof(v), 444), f"{v:+.2f}" if v else "0", 16, SLATE, False, "mm")
    label(d, (960, 487), f"平均差  {p['mean']:+.5f} 回", 23, TEAL, True, "mm")
    d.rounded_rectangle((43, 534, 1217, 725), 16, fill="white")
    label(d, (72, 569), "同じ世界の2条件を比較", 21, INK, True)
    for j, (title, val) in enumerate(
        [
            ("行動が分岐", p["changed"]),
            ("往復が減少", p["negative"]),
            ("往復は同数", p["ties"]),
            ("往復が増加", p["positive"]),
        ]
    ):
        x = 75 + j * 290
        label(d, (x, 618), title, 19, SLATE)
        label(d, (x, 670), f"{val:,} 世界", 33, TEAL if j == 0 else INK, True)
    label(
        d,
        (50, 757),
        f"行動が分かれたうち{report['same_count_changed_path']}世界では、往復回数は同じ。移動先の好みや動機はこの差からは分からない。",
        18,
        SLATE,
    )
    pic.save(out / "comparison.png")
    for name, example in report["examples"].items():
        i = example["index"]
        frames = []
        for t in range(15):
            pic = Image.new("RGB", (960, 645), PAPER)
            d = ImageDraw.Draw(pic)
            d.rectangle((0, 0, 960, 79), fill=INK)
            label(
                d,
                (31, 25),
                f"実験27    /    世界 {example['seed']}    /    "
                + ("平均差に最も近い例" if name == "typical" else "往復数の差が最大の例"),
                17,
                "#9ce6d9",
                True,
            )
            label(d, (30, 55), "上達の点を行動の学習に渡すと、どこで道が分かれるか", 22, "white", True)
            label(d, (923, 40), f"{t:02d} / 14 手", 24, "white", True, "rm")
            for j, (title, color) in enumerate([("点なし", SLATE), ("全体", TEAL)]):
                left = 51 + 478 * j
                top = 139
                side = 24
                path = [(8, 8)] + list(zip(z["x"][i, j, :t].astype(int), z["y"][i, j, :t].astype(int)))
                eaten = set()
                loops = 0
                for h in range(t):
                    if z["eaten"][i, j, h] > 0:
                        eaten.add(path[h + 1])
                    if h >= 2 and path[h - 2 : h] == path[h : h + 2] and path[h] != path[h + 1]:
                        loops += 1
                if t == 14:
                    require(loops == example["R"][j], "frame count")
                label(d, (left, 109), title, 23, color, True)
                label(d, (left + 384, 109), f"往復  {loops} 回", 21, color, True, "rm")

                def center(pos, left=left, top=top, side=side):
                    return (left + int(pos[0]) * side + 12, top + int(pos[1]) * side + 12)

                for row in range(16):
                    for col in range(16):
                        x, y = center((col, row))
                        d.rectangle((x - 11, y - 11, x + 11, y + 11), fill="#e1e8ea")
                        if z["food"][i, row, col] and (col, row) not in eaten:
                            d.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#d58a1a")
                if t:
                    d.line([center(pt) for pt in path], fill=color, width=5, joint="curve")
                x, y = center(path[-1])
                d.ellipse((x - 10, y - 10, x + 10, y + 10), fill=color, outline="white", width=2)
                total = float(z["body"][i, j, t - 1] + z["reserve"][i, j, t - 1]) if t else 8.0
                action = ["上", "右", "下", "左", "食べる"][z["action"][i, j, t - 1]] if t else "開始"
                label(d, (left, 551), action, 19, INK, True)
                label(d, (left + 384, 551), f"身体＋貯蔵  {total:.2f}", 18, SLATE, False, "rm")
            d.line((35, 582, 925, 582), fill=LIGHT, width=2)
            d.ellipse((45, 606, 57, 618), fill="#d58a1a")
            label(d, (68, 612), "餌　　 線は移動経路", 17, SLATE)
            first = example["first"]
            label(
                d,
                (915, 612),
                f"初めて行動が分かれたのは {first} 手目"
                if first and first <= t
                else "ここまでの行動は同じ",
                19,
                GOLD if first and first <= t else TEAL,
                True,
                "rm",
            )
            frames.append(pic)
        frames[0].save(
            out / (name + ".gif"),
            save_all=True,
            append_images=frames[1:],
            loop=0,
            duration=[950] + [480] * 13 + [2400],
            disposal=2,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--draw", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    root = args.root
    files = sorted((root / "records").glob("*.npz"))
    if args.dry_run:
        z = read(files[0])
        a = z["action"][:2, :, :2]
        np.testing.assert_array_equal(z["delivered"][:2, 0, :2], 0)
        print("two recorded steps", a.shape, "peak VRAM 0 MiB (CPU)")
        return
    summary = json.loads((root / "summary.json").read_text())
    u = read(root / "units.npz")
    records = []
    errors = {}
    for file in files:
        record = read(file)
        if args.audit:
            rows = replay(record["food"], record["split"], record, errors)
            ix = record["seed"] - summary["seed_base"]
            for key, val in rows.items():
                np.testing.assert_allclose(val, u[key][ix], atol=1e-10, rtol=0, err_msg=key)
        records.append(record)
    z = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    report = audit(root, summary, u, z)
    print("Recount OK", report["exp_id"], report["primary"], report["examples"])
    if args.audit:
        report["replay_max"] = errors
        args.audit.write_text(json.dumps(report, allow_nan=False, indent=1) + "\n")
    if args.draw:
        args.draw.mkdir(exist_ok=True, parents=True)
        draw(args.draw, report, z, u)


if __name__ == "__main__":
    main()
