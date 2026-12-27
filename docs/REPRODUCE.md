[Fluctlight Lab](../README.md) / [実験の結果](RESULTS.md)

# 実験を再現する

[独立査読の反映](review-01-18.md)後の実験02では、従来の実行コマンドに `--deterministic` を加えると、JAXの読み込み前にGPU演算の順序を固定する設定を要求します。既存の反対設定がある場合は停止します。無傷側も損傷時刻の通常更新を休み、以後は両側を同じ回数更新します。metrics.csv の flow_intact_mass と flow_intact_sim、summary.json の終点差、JAX版と設定を記録します。旧実行には無傷側の列はありません。

新 [Phase 0](PHASE_0.md)・[Phase 1](RESULTS.md#phase1) と旧 Stage 0 の T字迷路・Flow-Lenia は JAX と GPU を使います。

[実験09〜26の確認実行と実行版の一覧](RESULTS.md#phase1-index)から対象を選べます。統合後の main では保存履歴の検算とリプレイができます。実験12の確認を再現する場合は、[中断時の対照を再利用する手順](#nutrient)を参照してください。

## 1　環境を用意する

検証環境は WSL2 の Ubuntu 24.04、GeForce RTX 3060 Ti（8 GB）です。Git、GPU が見える Linux 環境、Python 3.11 または 3.12、`$HOME/.local/bin/uv` にある uv を前提にします。既存のチェックアウトがあれば、リポジトリのルートで始めてください。

```bash
git clone https://github.com/johukku/fluctlight-lab.git
cd fluctlight-lab
git status -sb
git log -1 --oneline
nvidia-smi
"$HOME/.local/bin/uv" --project envs/jax sync --frozen
```

<a id="settlement"></a>
## 実験26　練習時の精算と、その後の練習

[結果](RESULTS.md#settlement) · [承認計画](experiments/phase1-settlement.md) · [確認前に固定した組数](experiments/phase1-settlement-execution.md) · [全資料](results/settlement/)

### 保存した記録から判定と表示を再現する

WSLのネイティブ領域で、リポジトリのルートから実行する。図にはWindowsのメイリオ太字（`/mnt/c/Windows/Fonts/meiryob.ttc`）を使う。確認実行用のコマンドは再実行しない。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python scripts/report_settlement.py --dry-run
./scripts/run_jax.sh python scripts/review_settlement.py --dry-run
./scripts/run_jax.sh python scripts/review_settlement.py
out="$(mktemp -d)"
./scripts/run_jax.sh python scripts/report_settlement.py --audit "$out/audit.json" --draw "$out/figures"
./scripts/run_jax.sh python -m unittest discover -s tests -p 'test_settlement.py'
```

- 再集計はCPU。`--audit` と `--draw` は省略できる。指定がなくても保存値から四列、選例と区間を再計算する。`--audit` は種から見本だけを復元し、[全組の行動](results/settlement/confirm/units.npz)を固定したまま点と誤差を再構成する。新しい行動は選ばない。[照合結果](results/settlement/audit.json)の `posthoc` は初回精算などの事後分析。確認実行内の先頭32組だけは、選択からの倍精度照合も行った。
- [査読後の再集計](experiments/phase1-settlement-review.md)には `review_settlement.py` を使う。CPUのNumPyだけで保存行動を固定し、重み上限、基準値の寄与、精算ごとの確率差、既知の機会数、部分集合を点検する。既定の入力は `docs/results/settlement/confirm/`。表示の `way` または `history` の0はL、1はL′の履歴。確率は0〜1の値で表示する。履歴中の精算は独立標本として検定しない。確認実行のコードは `b8194ac` に固定され、現行版には査読後の境界処理の修正がある。
- `units.npz` の順序は `names`（L、Lp、I、L0、Lp0、plain）。`g` は組×条件×192枠、練習0・消去1・休み2。`points` は全点、`q` はそのうち次の練習に持ち越した精算分。`theta`、`chance`、`error` は主比較二条件だけで、行動後の予測、行動前の練習確率、行動後の外れ。`x` は判定に使った差で、練習だけはL′からLを引く。
- [非ゼロ精算の記録](results/settlement/confirm/payments.npz)は二条件の各履歴で、同じ精算直前の状態から通常の更新と補正を計算した。`unit`、`way`、`slot` は0始まり。`ordinary` と `adjusted` はそれぞれの更新直後の三択確率、`direct` は通常の重みから持ち越し分を除いた重みを引いたベクトル。`px_gap` と `odds_gap` は消去確率と練習対休みの対数確率比の検査。`summary.json` の最大差の枠番号は1始まり。
- `--draw` は[比較図](results/settlement/figures/comparison.png)、[48枠別の値](results/settlement/figures/by48.csv)、[選例と補助集計](results/settlement/figures/examples.json)とGIF二本を作る。26aの差が平均に最も近い種302006859が[通常例](results/settlement/figures/usual.gif)、負の組の中央値に最も近い種302002915が[逆の例](results/settlement/figures/reverse.gif)。同距離なら小さい種。全192枠の軌跡を使い、第1枠と以後の偶数枠までを順に描く。GIFは各97フレームで、最後の枠を長く表示する。

### 版と計算資源

計画版 `76ec1ba9f40ed65ef0fef47e24efcdda82389478` の[GitHub受領](results/settlement/plan-receipt.json)はイベント56789220017、2026年12月26日14時04分26秒UTC。[実行版の受領](results/settlement/confirm/receipt.json)はイベント56790134000、14時11分31秒UTC。ブランチ `refs/heads/codex/phase1-settlement` の先端、祖先関係、計画と871ファイルの一致を照合し、14時12分03秒UTCに確認を開始した。計画書の「未測定」は計画固定時の状態を表す。

| 段階と記録 | 実行版 | 組数 | 時間 | ピークVRAM／ホストRSS（MiB） |
|---|---|---:|---:|---:|
| [動作確認](results/settlement/smoke/summary.json) | `46707b8` | 8 | 5.89秒 | 352.001／869.62 |
| [開発](results/settlement/dev/summary.json) | `bb0357d` | 1,024 | 5.01秒 | 352.006／991.86 |
| [確認](results/settlement/confirm/summary.json) | `b8194ac` | 8,192 | 22.33秒 | 352.006／1,530.08 |

JAXのfloat32、積の精度 `highest`、TF32無効。ピークVRAMはJAXの使用中バイト数の最大値。ホストは実行プロセスの最大RSS。三段階とも開始前に各 `prediction.md` を保存。確認後に加えた表示・再集計のコードは実行版に含まれない。

<a id="forgetting"></a>
## 実験25・25B〜25H　記憶を消して学び直す

[結果と実行ID](RESULTS.md#forgetting) · [原案](experiments/phase1-forgetting.md) · [採用仕様と受領時刻](experiments/phase1-forgetting-execution.md) · [保存記録](results/forgetting/)

WSLのホーム配下のリポジトリで行う。25〜25Hの順に `plain free change timing aware rare patient habit`。確認実行は全て使用済み。以下は保存値の再集計・同じ履歴の復元・検査に限る。初めの二つはNumPyだけで動く。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_DEFAULT_MATMUL_PRECISION=highest
./scripts/run_jax.sh python scripts/check_forgetting.py
./scripts/run_jax.sh python scripts/check_forgetting.py --choices
./scripts/run_jax.sh python scripts/check_forgetting.py --second 4
./scripts/run_jax.sh python scripts/check_forgetting.py --replay 2
./scripts/run_jax.sh python scripts/review_knowing.py
./scripts/run_jax.sh --with pytest python -m pytest -q tests
```

1. `units.npz` の組内差から、正規近似の区間と判定を照合。再抽出は元の方法と別のPoisson重み4,000回で判定を比較する。`summary.json` の `table` に元の再抽出区間もある。確率は65,535、外れは16,384で割る。`e_turned` と `lost` は既に小数。`fell` は回数。
2. `--choices` は保存した行動と種から再計算する。25・25B・25C・25D・25Fで各組28・8・12・8・3条件。残りの三部分について全組の行動列は保存していない。
3. `--second 4` は先頭4組を別実装と照合。`--replay 2` は各部分の最初と最後の区画を復元し、選択・終端の重み・基準値のSHA-256を照合する。どちらも実行版と同じGPU・環境を推奨。`--part free` 等で限定可能。開発用の小さな点検は `./scripts/run_jax.sh python scripts/exp25.py --part free --dry-run`。固定集合外の8組で保存しない。
4. `review_knowing.py` は24の事後点検。最後はリポジトリ全体のテスト。追加のpytestはこの呼び出しだけで使う。

**25Bと25Cの記述値の再集計**　確認後に行った点検。25Bで、最後に消したまま練習しなかった組を数える。休んでも未練習のまま。25Cでは維持・反転ごとに、手掛かりだけが例外だったときの外れを比較する。採否には使わない。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python - <<'PY'
import numpy as np
for part in ['free', 'change']:
    with np.load(f'docs/results/forgetting/{part}/confirm/units.npz') as z:
        for name in ['G', 'D']:
            if part == 'free':
                i = list(z['names_choices']).index(name)
                bits = np.unpackbits(z['choices'][:, i], axis=-1)
                g = 2*bits[:, ::2] + bits[:, 1::2]
                pending = np.zeros(len(g), bool)
                for a in g.T:
                    pending = (a == 1) | ((a == 2) & pending)
                print(name, (g == 0).sum(1).mean(), (g == 1).sum(1).mean(), pending.sum())
            else:
                i = list(z['names_branch_by_hint']).index(name)
                print(name, z['branch_by_hint'][:, i, :, 1].mean(0)/16384)
PY
```

**比較図と5本のリプレイ**　描き直すだけなら配布した `confirm-replays.npz` を使う。`--collect` は作成時に行った処理で、必要な区画を復元して保存済みのハッシュと外れを照合し、同ファイルを書き直す。表示する点は採点値で、身体の信号や基準値を含む重みの変化とは別。1コマで4枠進み、縦軸の範囲は左右で共通。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
r=docs/results/forgetting
out=$(mktemp -d)
./scripts/run_jax.sh python scripts/replay_forgetting.py "$r" --dry-run
./scripts/run_jax.sh python scripts/plot_forgetting.py "$r" "$out/comparison.png"
for x in free-usual free-other change-usual change-other aware-usual; do
  ./scripts/run_jax.sh python scripts/replay_forgetting.py "$r" "$out/$x.gif" --example "$x"
done
echo "$out"
```

[事前の規則14.8節](experiments/phase1-forgetting-execution.md)に従い、組内の外れの差が全組の平均に最も近い組、または符号が逆の組の中でその平均に最も近い組を選んだ。同距離では番号の小さい組。25Cは反転した枝の期待値で選び、GIFは実現した一経路を示す。25Eは後半全体で選び、最後の192枠だけ表示する。

| 比較 | 正／同／負 | 平均に近い種 | 逆の種 |
|---|---:|---|---|
| 25B　G−D、一生 | 1,768／1／6,423 | [275000922](results/forgetting/confirm/free-usual.gif) | [275002644](results/forgetting/confirm/free-other.gif) |
| 25C　G−D、反転直後の初練習 | 7,750／2／440 | [278000068](results/forgetting/confirm/change-usual.gif) | [278004734](results/forgetting/confirm/change-other.gif) |
| 25E　強さを使えるG−I、後半 | 8,183／0／9 | [284000179](results/forgetting/confirm/aware-usual.gif) | 選例の対象外 |

**開発時の丸めの点検**　[記録](results/forgetting/explored/rounding.txt)は `export XLA_PYTHON_CLIENT_PREALLOCATE=false` の後、`./scripts/run_jax.sh python docs/results/forgetting/explored/rounding.py free` 等で再現する。全8部分の開発各1,024組。続いて `--try free`、`--try timing`、`--try patient` と、先の出力の `which` にある2件を `--explain patient 289000394 "I .95"`、`--explain habit 292000646 "I .95"` で確認する。確認用の種は使わない。

<a id="knowing"></a>
## 実験24・24B〜24E　学び終えたら離れるか、変わったら戻るか

[Astraの原案](experiments/phase1-knowing.md) · [原案の点検・変更の説明・実行の記録](experiments/phase1-knowing-execution.md) · 確認の実行前記録：[24](results/knowing/plain/confirm/prediction.md)・[24B](results/knowing/known/confirm/prediction.md)・[24C](results/knowing/fade/confirm/prediction.md)・[24D](results/knowing/strength/confirm/prediction.md)・[24E](results/knowing/turning/confirm/prediction.md) · [結果](RESULTS.md#knowing)

確認は一度だけの規則なので、`--stage confirm` は記録があれば開始を拒む。検算には保存記録を使う。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
for p in plain known fade strength turning; do ./scripts/run_jax.sh python scripts/exp24.py --part $p --dry-run; done
./scripts/run_jax.sh python -m unittest discover -s tests -p 'test_knowing.py'
```

`plain` が24、`known` が24B、`fade` が24C、`strength` が24D、`turning` が24E。`--dry-run` は計画外の種で8組を動かし、参照計算との照合とピークVRAMを表示する。何も保存しない。

**実験コードを読み込まない別集計。** 全ての項目の値・区間・判定を、組ごとの記録から計算し直す。組の引き直しは、実験とは違う方法で行う。GPUは要らない。

```bash
./scripts/run_jax.sh python scripts/check_knowing.py
./scripts/run_jax.sh python scripts/check_knowing.py --replay 3
./scripts/run_jax.sh python scripts/check_knowing.py --second 2
./scripts/run_jax.sh python scripts/check_knowing.py --fresh
./scripts/run_jax.sh python scripts/check_habit.py --review --forecast
```

`--replay 3` は、部分ごとに3区画を種から作り直し、SHA-256を照合する。JAXの版やGPUが違うと、SHA-256は変わりうる。`--second 2` は、計画書だけを読んで書いた、もう一つの実装で2組の全条件をたどる。`--fresh` は、覚えた予測を、一度も使っていない例で試す（三つともGPU）。最後の行は、実験23Cの事後点検の数を計算し直す。

**図とリプレイ。** 図は保存記録だけを読む。リプレイは、選んだ組を種から動かし直し、SHA-256と訪問回数が保存値と一致しなければ止まる（`--collect`、GPU）。絵は、そこで保存した履歴だけから描く。例を選ぶ規則は `replay_knowing.py` の冒頭にある。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
R=docs/results/knowing
./scripts/run_jax.sh python scripts/plot_knowing.py $R /tmp/comparison.png
for k in twins luck returned noticed fooled stuck; do ./scripts/run_jax.sh python scripts/replay_knowing.py $R /tmp/$k.gif --example $k; done
```

**提言のための探索。** 上達の点の数え方を三通りに替え、裏返り続ける世界と、一度だけ裏返る世界を比べる。判定はしない。CPUだけで動く。

```bash
./scripts/run_jax.sh python scripts/explore_worsening.py --dry-run
```

**計画と文章の粗探しで行った探索。** 採点の揺れ、好奇心の強さと回数表、固まり方、理想の相手。判定はしない。CPUだけで約1分。出力は同じ場所の `review_*.txt` に上書きされる。

```bash
./docs/results/knowing/explored/run.sh --dry-run
```

**記録の読み方。** 選択の順は、左・右・硬貨・見送り。名前の `|L`・`|R` は、生まれる前に学んだ側。

- `*/confirm/units.npz`　p（窓ごとの選ぶ確率、65535分の1）・looks（訪問回数）・last（最後の確率）・wrong（外れ、16384分の1）・at（その回の後の外れ）・taught（追加学習の直後の外れ）。並びは［組, 条件, …］で、条件の名前は `names_*`、窓・学び手・時点の名前は `windows`・`learners`・`spans`・`marks`。部分ごとに、判定と主な記述に使う条件だけを残した。
- `*/confirm/curves.npz`　全条件の、回ごとの平均（図に使う）。
- `*/confirm/checked.npz`　先頭2組の全行動。`*/confirm/digest.txt`　区画ごとのSHA-256。
- `confirm-replays.npz`　リプレイの六組の履歴。

学び手（`learners`）は、self＝本人、borrowed＝同じ日程で見本だけ別、mirror＝左右を入れ替え、anywhere＝無作為な場所、not noise＝左右のどちらか、best＝外れの大きいほう。本人のほかは、本人の選択に影響しない。

<a id="checking-habit"></a>
## 実験23・23B・23Cと価格の再検証　生まれつきの確かめ癖

[Astraの原案](experiments/phase1-checking-habit.md) · [査読の採否・変更の説明・実行の記録](experiments/phase1-checking-habit-execution.md) · 確認の実行前記録：[価格](results/checking-habit/price/confirm/prediction.md)・[23](results/checking-habit/main/confirm/prediction.md)・[23B](results/checking-habit/switch/confirm/prediction.md)・[23C](results/checking-habit/audit/confirm/prediction.md) · [結果](RESULTS.md#checking-habit)

確認は一度だけの規則なので、`--stage confirm` は記録があれば開始を拒む。検算には保存記録を使う。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
for p in price main switch audit; do ./scripts/run_jax.sh python scripts/exp23.py --part $p --dry-run; done
./scripts/run_jax.sh python -m unittest discover -s tests -p 'test_habit.py'
```

`price` が価格の再検証、`main` が23と23P、`switch` が23B・23S・23R、`audit` が23C。`--dry-run` は計画外の種で8組を動かし、参照計算との照合とピークVRAMを表示する。何も保存しない。

**実験コードを読み込まない別集計。** 全ての不等式の値・区間・判定、割合の範囲、値段の反転が範囲の中にあること、全条件の一生の手取りと生存を照合する。GPUは要らない。

```bash
./scripts/run_jax.sh python scripts/check_habit.py
./scripts/run_jax.sh python scripts/check_habit.py --after
./scripts/run_jax.sh python scripts/check_habit.py --old
./scripts/run_jax.sh python scripts/check_habit.py --replay 3
```

`--after` は、死亡の時期などの確認後の集計。`--old` は、実験22Bの9つの値段だけから、交点が範囲の外にあることと、延ばし方で値が1.24〜1.32に変わることを示す。`--replay 3` は、四つの部分から3区画ずつを種から作り直し、SHA-256を照合する（GPU）。JAXの版やGPUが違うと、SHA-256は変わりうる。

**丸めへの敏感さ。** 選び方の鋭さを100万分の1ずらして23Bの先頭512組を生き直させ、変わった一生の割合と、平均の動きを比べる（GPU、確認後の検査）。値は `confirm/nudge.json`。コミット済みの版からだけ動く。`--dry-run` は32組で、何も保存しない。

```bash
./scripts/run_jax.sh python scripts/nudge_habit.py --dry-run
```

**図とリプレイ。** 図は保存記録だけを読む。リプレイは、選んだ一組の一生を種から動かし直し、摂取量・支払い・死亡日が保存値と一致しなければ止まる（GPU）。例を選ぶ規則は `replay_habit.py` の冒頭にある。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
R=docs/results/checking-habit
./scripts/run_jax.sh python scripts/plot_habit.py $R /tmp/comparison.png --stage confirm
for k in helped harmed parted quit; do ./scripts/run_jax.sh python scripts/replay_habit.py $R /tmp/$k.gif --stage confirm --example $k; done
```

**記録の読み方。** 食べた量は1/8、払った料金は1/16を単位とする整数。世界の順はA・B・C。条件の順は `names`。`R90|UN` は「9割で生まれ、振り返りで学び、49日目に本物からでたらめへ変わる」。合図は U＝本物、N＝硬貨、M＝1割外れる本物、D＝別の系列。`F` は固定、`T` はいつもの学び方、`R` は振り返り、`W` は一度外れたらやめる、`A` は答え合わせ。`50-10` は「48日目まで50%、その後10%」。

- `price/confirm/units.npz`　felt（教訓）・gain（固定12室の得）・gain_all（1日の得）・body・square（夜の身体の平均と二乗平均）。[組, 学び方, 値段, 枝]。三世界の平均。
- `main`・`switch`・`audit` の `confirm/units.npz`　food・fee（一生）、food48・fee48（48日まで）、last（生きて終えた最後の日）、paid（払った日数）［組, 世界, 条件］。`switch` の pair は、比べる二つの条件の、共通して生きた最後の日の払う確率。
- `*/confirm/curves.npz`　生きている個体の、日ごとの合計（図に使う）。
- `*/confirm/checked.npz`　先頭2組の全行動。`*/confirm/digest.txt`　区画ごとのSHA-256。

固定確率の個体では、記録の q を読まない。払う重みを使わないので、生まれたときの値のまま動かない。

<a id="when-to-check"></a>
## 実験22・22Bと21Cの再点検　自分の判断を、いつ確かめるか

[Astraの原案](experiments/phase1-when-to-check.md) · [点検・変更の説明・実行の記録](experiments/phase1-when-to-check-execution.md) · 確認の実行前記録：[21C再点検](results/when-to-check/recheck/confirm/prediction.md)・[22](results/when-to-check/main/confirm/prediction.md)・[22B](results/when-to-check/extend/confirm/prediction.md) · [結果](RESULTS.md#when-to-check)

確認は一度だけの規則なので、`--stage confirm` は記録があれば開始を拒む。検算には保存記録を使う。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
for p in recheck main extend; do ./scripts/run_jax.sh python scripts/exp22.py --part $p --dry-run; done
./scripts/run_jax.sh python -m unittest discover -s tests -p 'test_checking.py'
```

`recheck` が21Cの再点検、`main` が22、`extend` が22B。`--dry-run` は計画外の種で8組を動かし、参照計算との照合とピークVRAMを表示する。何も保存しない。

**実験コードを読み込まない別集計。** 異変の後に元へ戻る確率と、形の出やすさを、隠れた経路の足し上げで作り直す。その上で、22の15個、22Bの17個、21C再点検の11個の不等式の値・区間・判定と、全条件の一生の手取りを照合する。`--replay 3` は、三つの部分から3区画ずつを種から作り直し、摂取・支払い・生存・終わりの重みと、複製の結果のSHA-256を保存値と比べる（GPU）。

```bash
./scripts/run_jax.sh python scripts/check_checking.py
./scripts/run_jax.sh python scripts/check_checking.py --replay 3
```

再生は本番と同じ組数で計算する。組数を変えると最後の桁が変わり、まれに僅差の選択が分かれて別の一生になる。本実行では、先頭32組を二通りの組数で動かし、食い違った一生の数を `summary.json` の `checks.again_apart` に残した。JAXの版やGPUが違う場合も、SHA-256は変わりうる。

**図とリプレイ。** 図は保存記録だけを読む。リプレイは、選んだ一組の一生を種から動かし直し、摂取量・支払い・払う重みが保存値と一致しなければ止まる（GPU）。例を選ぶ規則は `replay_checking.py` の冒頭にある。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
R=docs/results/when-to-check
./scripts/run_jax.sh python scripts/plot_checking.py $R /tmp/comparison.png
./scripts/run_jax.sh python scripts/replay_checking.py $R/extend/confirm /tmp/split.gif --example split
./scripts/run_jax.sh python scripts/replay_checking.py $R/extend/confirm /tmp/loss.gif --example loss
```

**記録の読み方。** 食べた量は全て1/8を単位とする整数。世界の順はA・B・C、形の順は「一度・二度」（22）または「その他・一度・二度」（22B）。22Bの値段の検査は、確認版では 0、1/16、2/16、……、8/16 の**9つ**（計画の文書に挙げた5つを含む）。

`checking_stats.crossing` と `check_checking.py` の交点は、範囲の中で符号が変わらなくても、端の2点を延ばして値を出す。22Bの公開値を再現するためだけに残している。[H12の値はこの延長だった](RESULTS.md#when-to-check-correction)。`check_habit.py --old` は、同じ記録から、交点が範囲の外にあることと、延ばし方による違いを表示する。

- `main/confirm/decisions.npz`　未来の乱数を使う前に書いた、32期目の本人の状態と払う確率。
- `main/confirm/units.npz`　locked は固定8室の摂取を96未来（配置3・鏡像2・各16本）で合計した値［組, 世界, 形, 次の期が古い側・新しい側, 枝］。枝の順は、本人・払う・払わない・後出し・偽の合図・無料。paid_own は本人の枝で払った回数、pay は払う重み、food・paid・last は一生の摂取・支払い回数・生きた期数。`_rest` は、本人と最強の固定規則だけを動かした残りの組。
- `extend/confirm/units.npz`　food・paid・last［組, 世界, 条件］。条件の順は names。`|1` は役に立つ合図、`|0` は役に立たない合図。pay は最後の払う重み［組, 世界, 学ぶ条件, 形］で、払う確率は `1/(1+exp(−2w))`。copied_gain と copied_felt は、値段9通りでの確認の得と、本人が受け取った教訓。
- `recheck/confirm/units.npz`　food・last と、own の三つの重み［組, 世界, 切る・通す, 形］。
- `*/confirm/digest.txt`　区画ごとのSHA-256。行動列は先頭の少数の組だけを `checked.npz` に残した。

<a id="anomaly"></a>
## 実験21・21B・21C　異変をどう受け止めるか

[Astraの原案](experiments/phase1-anomaly.md) · [点検・変更の説明・実行の記録](experiments/phase1-anomaly-execution.md) · 確認の実行前記録：[21・21B](results/anomaly/token/confirm/prediction.md)・[21C](results/anomaly/own/confirm/prediction.md) · [結果](RESULTS.md#anomaly)

確認は一度だけの規則なので、`--stage confirm` は記録があれば開始を拒む。検算には保存記録を使う。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
for p in token own; do ./scripts/run_jax.sh python scripts/exp21.py --part $p --dry-run; done
./scripts/run_jax.sh python -m unittest discover -s tests -p 'test_anomaly.py'
```

`token` が21と21B（同じ実行を別々に採点）、`own` が21C。`--dry-run` は計画外の種で8組を動かし、参照計算との照合とピークVRAMを表示する。何も保存しない。

**実験コードを読み込まない別集計。** 札・真の確率・72の規則の予想を全組で作り直し、109の選び方の摂取量、21の8項目、21Bの6項目、21Cの13項目の値・区間・判定、提案ファイルのSHA-256を照合する。`--replay 6` は、21と21Cの6区画ずつを種から作り直し、行動・摂取・終わりの重みのSHA-256を保存値と比べる（GPU、合わせて約30秒）。

```bash
./scripts/run_jax.sh python scripts/check_anomaly.py
./scripts/run_jax.sh python scripts/check_anomaly.py --replay 6
```

再生は、暮らしを本番と同じ組数で計算する（21は512組ずつ）。組数を変えると最後の桁が変わり、まれに僅差の選択が分かれて別の一生になる。JAXの版やGPUが違う場合も、SHA-256は変わりうる。空腹の合計は、同じ環境でも最後の一桁が変わることがあるので、SHA-256に含めていない。

**図とリプレイ。** 図は保存記録だけを読む。リプレイは、選んだ一組の一生を種から動かし直し、摂取量と重みが保存値と一致しなければ止まる（GPU）。例を選ぶ規則は `replay_anomaly.py` の冒頭にある。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
R=docs/results/anomaly
./scripts/run_jax.sh python scripts/plot_anomaly.py $R /tmp/comparison.png
./scripts/run_jax.sh python scripts/replay_anomaly.py $R/own/confirm /tmp/win.gif --example win
./scripts/run_jax.sh python scripts/replay_anomaly.py $R/own/confirm /tmp/loss.gif --example loss
```

**記録の読み方。** 食べた量は全て1/8を単位とする整数。世界の順はA・B・C。

- `token/confirm/decisions.npz`　評価未来の乱数を使う前に書いた提案。`guess_` は次の期の予想（＋1・−1）、`act_` は点を通すかどうか。[組, 世界]。
- `token/confirm/units.npz`　food は128未来の合計［組, 状態, 通す・止める, 次期＋・−］。状態の初めの三つが自然な暮らし（A・B・C）、残り四つが受け手（一度・二度とその反転）。chance は次期が＋になる真の確率、tokens は二枚の札の合計［組, 世界, 一度・二度］、true と seen は40期の符号（後の8期が直前の経験）。
- `own/confirm/units.npz`　total・last・lived は生涯の摂取量・生き延びた期数・生きた室数［組, 世界, 条件］。条件の順は `summary.json` の `lives`。own_weights は「異変なし・一度・二度」の重み、after は重みを交換した後の16期の摂取量［組, 自分の重み・交換した重み, 世界］。
- `*/confirm/digest.txt`　区画ごとの行動・摂取と終わりの重みのSHA-256。行動列そのものは、先頭の少数の組だけを `checked.npz` に残した。

<a id="durable-change"></a>
## 実験20・20B・20C　変化の起き方と、学びの残り方

[Astraの原案](experiments/phase1-durable-change.md) · [実行仕様と記録](experiments/phase1-durable-change-execution.md) · 確認の実行前記録：[20](results/durable-change/core/confirm/prediction.md)・[20B](results/durable-change/fade/confirm/prediction.md)・[20C](results/durable-change/tally/confirm/prediction.md) · [結果](RESULTS.md#durable-change)

確認は一度だけの規則なので、`--stage confirm` は記録があれば開始を拒む。検算には保存記録を使う。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
for p in core fade tally; do ./scripts/run_jax.sh python scripts/exp20.py --part $p --dry-run; done
./scripts/run_jax.sh python -m unittest discover -s tests -p 'test_durable.py'
```

`core` が20、`fade` が20B、`tally` が20C。`--dry-run` は計画外の種で8組を動かし、参照計算との照合とピークVRAMを表示する。何も保存しない。

**実験コードを読み込まない別集計。** 保存した状態から判断をやり直し、主な16項目の値・区間・判定、提案ファイルのSHA-256、先頭64組の一室ごとの摂取を照合する。NumPyだけで数秒。`--replay 12` は、12区画（64組×128未来×四世界×二枝）を種から作り直し、行動・環境・終状態のSHA-256を保存値と比べる（GPU、約1分）。

```bash
./scripts/run_jax.sh python scripts/check_durable.py
./scripts/run_jax.sh python scripts/check_durable.py --replay 12
```

再生は、履歴を本番と同じ1,024組ずつ計算する。64組ずつに変えると、行動は同じでも重みの最後の桁が変わり、SHA-256は一致しない。JAXの版やGPUが違う場合も、終状態のSHA-256は変わりうる。

<a id="durable-audit"></a>
### 統合時の事後検算

実験20本体の確認記録は192区画。全区画を照合する場合は次のコマンドを使う。20B・20Cの保存記録も再集計する。新しい確認実行や台帳への追記は行わない。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python scripts/check_durable.py --replay 192
```

20Bの主比較2型の判断と、20Cの「2期の札 − 1期の札」を世界別に検算する。20Bの記録の型順は標準、薄れる型、追加の4型。20Cの餌量は1/8単位で128未来の合計、世界順はS・I・E・L。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python - <<'PY'
import numpy as np

with np.load('docs/results/durable-change/fade/confirm/units.npz') as a:
    assert np.all(a['record'][:, 0, 1] == 64)
    assert np.all(a['record'][:, 1, 1] == -64)
    same = a['record'][:, None, :, 1] > 0
    fast = np.array([False, True])[None, :, None]
    short = a['short'][:, None, None].astype(int)
    action = np.where(fast & same, short, 1 - short)
    tie = np.abs(a['see_delta'][:, None, None]) <= 1e-7
    action = np.where(tie, a['coin'][:, None, None], action)
    assert np.array_equal(action, a['long'][:, :2, :])
    print('20B', len(short), a['ready'].sum(), action.size)
with np.load('docs/results/durable-change/tally/confirm/units.npz') as a:
    delta = (a['food'][..., 0].astype(float) - a['food'][..., 1]) / (8 * 128)
    change = a['pick_tally2'].astype(float) - a['pick_tally1']
    diff = change * delta
    print('20C', diff.mean(0), diff.mean())
PY
```

20Bは8,192組、有効8,186組、全32,768判断。20Cの四世界平均は −0.001334。[結果と解釈](RESULTS.md#durable-change)

**図とリプレイ。** 保存記録だけを読む。方策は動かさない。例を選ぶ規則は `replay_durable.py` の冒頭にある。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
R=docs/results/durable-change
./scripts/run_jax.sh python scripts/plot_durable.py $R /tmp/comparison.png
./scripts/run_jax.sh python scripts/replay_durable.py $R/core/confirm /tmp/win.gif --example win
./scripts/run_jax.sh python scripts/replay_durable.py $R/core/confirm /tmp/loss.gif --example loss
```

**記録の読み方。** 食べた量は全て1/8を単位とする整数。世界の順はS・I・E・L、枝の順は通す・止める。

- `core/confirm/units.npz`　出発状態（weights〜gate）、lean は期の始めに豊富+1・乏しい−1、record は過去64期の符号の合計［組, 世界, 室］、choice は15の選び方の答え［組, 世界, 選び方］（順番は `models/durable.py` の `RULES`）、food は128未来の合計［組, 枝, 世界, 1・2・4・8・16・32・64室］、need は二乗不足の累計の平均。
- `core/confirm/futures.npz`　全ての組と未来の、止めた枝の総量 off、二枝の差 gain、生きた室数 lived。
- `core/confirm/digest.txt`　64組ごとの行動・環境・終状態のSHA-256。行動列そのものは、先頭64組×未来8本だけを `checked.npz` に残した。
- `fade/confirm/units.npz`　food は［状態, 型, 世界P・Q, 枝］、gain は室ごとの累計の差。型の順は `summary.json` の `rates`。
- `tally/confirm/units.npz`　notes は期ごとの札の増減［組, 世界, 期］、pick_ は選び方ごとの答え、num_ はその元の数。

<a id="foresight-depth"></a>
## 実験19B・19C　更新の持ち主と、効き目の寿命

[計画](experiments/phase1-foresight-depth.md) · [実行の記録](experiments/phase1-foresight-depth-execution.md) · [確認の実行前記録](results/foresight-depth/confirm/prediction.md) · [結果](RESULTS.md#foresight-depth)

確認は一度だけの規則なので、`--stage confirm` は記録があれば開始を拒む。検算には保存記録を使う。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python scripts/exp19depth.py --dry-run
./scripts/run_jax.sh python -m unittest discover -s tests -p 'test_foresight_depth.py'
```

テストには、保存した組と状態から B1〜B4・C1・C2・C4・C5 を計算し直し、公開した判定と比べる検査が入っている。C3は集計値だけを保存した。

**事後の追試（同じ餌場で育った二体）。** 一度だけの規則なので、台帳に記録があれば開始を拒む。`--dry-run` は計画外の種で64組を動かし、配線だけを確かめる。

```bash
./scripts/run_jax.sh python scripts/exp19depth_shared.py --dry-run
```

**Astraの検算と、回収した検証コード。** 前者は保存記録の再集計と、事後の追試の再計算（GPU、約1分）。後者は独立検証者（Claude）が書いた実装で、JAXも研究室のコードも使わない。種はコードの中にある。

```bash
for k in records shared; do ./scripts/run_jax.sh python - < docs/results/foresight-depth/astra-check/$k.py; done
cd docs/results/foresight-depth/recovered
PY=../../../../envs/jax/.venv/bin/python
$PY natural.py; $PY habit.py; $PY habit.py ages
```

**実験19の厳密な値。** 判断に関わる52,488通りの履歴を全て数え上げる。GPUも乱数も使わない。数秒。

```bash
./scripts/run_jax.sh python scripts/exact_foresight.py --dry-run
./scripts/run_jax.sh python scripts/exact_foresight.py
```

**図とリプレイ。** 保存記録だけを読む。方策は動かさない。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
R=docs/results/foresight-depth/confirm
./scripts/run_jax.sh python scripts/plot_foresight_depth.py "$R" /tmp/comparison.png
./scripts/run_jax.sh python scripts/replay_foresight_depth.py "$R" /tmp/first.gif --example first
./scripts/run_jax.sh python scripts/replay_foresight_depth.py "$R" /tmp/exception.gif --example exception
```

**記録の読み方。** `owner.npz` は19Bの主条件（餌の差0.875・512室）。形は［組, 二体, …］。cue は豊富・乏しい・中間の入口、off は点なしの更新後の重み、d は点が作る更新、share は「行くはずだった確率」の痕跡、point は点、stale は32室前の確率、at は判断した室。ほかの11条件は `summary.json` の集計だけを残した。`lasting.npz` は［状態, 室］で、flat・deaf・hold・swap の順に均等、基準値に知らせない、続く、入れ替わる世界。weights は通す−止めるの重みの差、rich は豊富な餌の確率差、need は二乗不足の減り。値は64通りの未来の平均。事後の追試は `shared/summary.json` の集計だけを保存した。

<a id="foresight"></a>
## 実験19　一度だけ点を使う判断

[計画](experiments/phase1-foresight.md) · [実行仕様](experiments/phase1-foresight-execution.md) · [確認の実行前記録](results/foresight/confirm/prediction.md) · [結果](RESULTS.md#foresight) · [リプレイ](#foresight-replay)

確認は一度だけの規則なので、`--stage confirm` は台帳か公開記録に確認があれば開始を拒む。リモート先端が実行版と一致することも要求するため、後の版からは動かない。検算には保存記録を使う。

### 種から作り直して全行を照合する

JAX、研究室の集計関数、参照照合のどれも使わない。種から1組ずつ素のPythonで計算し、行動・提案・得点・利益・予測誤差・自然経路を保存記録と比べる。不一致なら例外で止まる。4プロセスで数秒。

```bash
./scripts/run_jax.sh python scripts/audit_foresight.py docs/results/foresight/confirm --dry-run
for stage in dev confirm; do
  ./scripts/run_jax.sh python scripts/audit_foresight.py "docs/results/foresight/$stage"
done
```

### 元の実装で同じ値になるか

保存ファイルや台帳に書き込まず、元のJAX実装の出力を保存記録と比べる。下は開発256組。`stage` を confirm にすると確認の種を再計算する。同じ種の再計算は新しい標本ではない。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python -m unittest discover -s tests -p 'test_foresight.py'
./scripts/run_jax.sh python scripts/exp19_foresight.py --dry-run
./scripts/run_jax.sh python - <<'PY'
import sys
sys.path.insert(0,'scripts')
import jax, numpy as np
jax.config.update('jax_default_matmul_precision','highest')
import exp19_foresight as e
from fluctlight.foresight_reference import check
stage='dev'
root=e.ARCHIVE/stage
z=e.sample(stage)
with np.load(root/'inputs.npz') as f:
    for k in f.files: np.testing.assert_array_equal(f[k],z[k])
r=e.simulate(z)
e.inspect(z,r)
print(check(z,r)['max_error'])
for name in ('given','free'):
    now=e.flat(r[name]['fork'])
    with np.load(root/f'fork_{name}.npz') as f:
        for k in f.files: np.testing.assert_array_equal(f[k],now[k],err_msg=k)
print(stage,'全配列が一致')
PY
```

**記録の読み方。** `inputs.npz` は入力。place は U・A・B の物理的な入口、cue はAが豊富な世界の印（符号を反転するともう一方）、lot はUの餌の抽選、coin は同点の抽選。`paths.npz` は指定経路 given と自然経路 free の12室。`fork_*.npz` は分岐で、own は本人に渡した値、view は見積もり、choice は［組, 世界, 方式］の提案（1が通す、方式の順は summary.json の arms）、real は［組, 通す・止める］の結果。real/room はさらに［世界］を持つ。自然経路の分岐は `paths.npz` の free/ready が真の組だけが有効。`paired.csv` の delta はAが豊富な世界でのON−OFF、`_plus` はAが豊富な世界、`_minus` はBが豊富な世界の提案。

<a id="foresight-replay"></a>
### 図とGIFの再生

保存記録だけを読む。例は summary.json の examples（先頭、得点が正・負・0の最初の組を重複なし）。負の組はない。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
out=$(mktemp -d)
root=docs/results/foresight/confirm
./scripts/run_jax.sh python scripts/plot_foresight.py "$root" "$out/effects.png"
for i in 0 5; do
  ./scripts/run_jax.sh python scripts/replay_foresight.py "$root" "$out/foresight-$i.gif" --index "$i"
  cmp "$out/foresight-$i.gif" "docs/figures/foresight-$i.gif"
done
cmp "$out/effects.png" "$root/effects.png"
```

<a id="scoring"></a>
## 実験18　最初の訓練をどの見本で採点するか

[計画](experiments/phase1-scoring.md) · [開発設定](results/scoring/pilot/prediction.md) · [確認設定](results/scoring/confirm/prediction.md) · [結果](RESULTS.md#scoring) · [リプレイ](#scoring-replay)

WSL2ホーム配下。開発を再現するなら `e36d7fe` で下のstageをpilotに変える。確認は開発の全記録を含む `a2d3e50` を使う。確認数を決めるときは、開発の訪問数から4差と設計値を作り直し、記録との一致を要求する。実行すると台帳に追記される。保存値の検算だけなら次のブロックを飛ばす。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
stage=confirm
git status -sb
git log -1 --oneline
./scripts/run_jax.sh python -m unittest discover -s tests -p 'test_scoring*.py'
./scripts/run_jax.sh python scripts/exp18_scoring.py --dry-run
./scripts/run_jax.sh python scripts/exp18_scoring.py --stage "$stage"
```

### 保存された入出力と主比較の検算

以下は確認記録を収録した版で実行する。Pはsave、Qはold、Rはtrain。各室の行動を2で整数除算すると物理的な入口、余りが左右になる。組ごとにrolesで入口をK・U・Nへ戻す。paired.csvのCは現在の見本での進捗、scoreは採点値、adjustmentはその差。いずれも後半のKだけの合計で、係数を掛ける前の値。first_trainingの0は後半のKで訓練しなかった組。PとQが同じ行動をする期間を、Pの訓練の有無にかかわらず照合する。以下の回数式は今回の全入口訪問済みの標本で使える。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python - <<'PY'
from pathlib import Path
import json
import numpy as np
eq=np.testing.assert_array_equal
for stage in ('pilot','confirm'):
    p=Path('docs/results/scoring')/stage
    s=json.loads((p/'summary.json').read_text())
    t=np.genfromtxt(p/'paired.csv',delimiter=',',names=True)
    n=len(t)
    with np.load(p/'inputs.npz') as z:
        roles=z['roles']
        eq(z['seed'],t['seed'])
        eq(z['seed'],np.arange(n)+s['seed_base'])
    with np.load(p/'decisions.npz') as rec:
        acts=dict(rec)
    rates={}
    for name,u in acts.items():
        assert u.shape==(n,256) and u.max()<6
        eq(u[:,:128],acts['rule_save_on'][:,:128])
        if name.endswith('_off'):eq(u,acts['rule_save_off'])
        if name.startswith('same_') and name.endswith('_on'):eq(u,acts['same_save_on'])
        dest=roles[np.arange(n)[:,None],u//2]
        for c,role in enumerate("KU"):
            count=(dest==c).reshape(n,4,64).sum(2)
            for j in range(4):eq(count[:,j],t[f'{name}_{role}{j}'])
            eq(count.sum(0),s['cells'][name]['blocks'][role])
        k=dest==0
        m=k[:,128:].sum(1)
        rates[name]=100*m/128
        before=k[:,:128].any(1)
        train=('_train_' in name)&before
        q=(m+train)//2
        if '_save_' in name:
            mask=k[:,128:].cumsum(1)-k[:,128:]<2
            eq(u[:,128:][mask],acts[name.replace('_save_', '_old_')][:,128:][mask])
        if name.startswith('rule'):
            np.testing.assert_allclose((9/16)**q,t[name+'_loss'],atol=1e-7,rtol=1e-6)
            assert all((dest[:,:128]==c).any(1).all() for c in range(3))
            old=(q>0)&before&('_save_' not in name)
            expected=(1-(9/16)**q)/3-old/6
            np.testing.assert_allclose(t[name+'_score'],expected,atol=1e-7,rtol=0)
        else: eq(t[name+'_score'],0)
    P,Q,R=[rates['rule_'+mode+'_on'] for mode in ('save','old','train')]
    X=np.column_stack((P-Q,Q-R,P-2*Q+R,P-R))
    rng=np.random.default_rng(180001)
    samples=np.vstack([X[rng.integers(0,n,(100,n))].mean(axis=1) for _ in range(200)])
    ci=np.quantile(samples,[.00625,.99375],axis=0)
    for j,key in enumerate("ABDG"):
        v=s['primary'][key]
        eq(t[key],X[:,j])
        eq(ci[:,j],v['ci'])
        eq(v['mean'],X[:,j].mean())
        eq([v['positive'],v['tied'],v['negative']],[(X[:,j]*r>0).sum() if r else (X[:,j]==0).sum() for r in [1,0,-1]])
        half=2.498*X[:,j].std(ddof=1)/np.sqrt(n)
        np.testing.assert_allclose(v['normal'],v['mean']+np.array([-half,half]),atol=1e-12)
    print(stage,n,X.mean(0),ci,flush=True)
PY
```

<details>
<summary>事後検算　PとQで初回の採点が分かれた直後の1室と、後半32室ごとの訪問率</summary>

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python - <<'PY'
from pathlib import Path
import numpy as np
root=Path("docs/results/scoring/confirm")
t=np.genfromtxt(root/"paired.csv",names=True,delimiter=",")
with np.load(root/"inputs.npz") as f:
    roles=f["roles"]
names=["rule_"+s+"_on" for s in ["save","old","train"]]
with np.load(root/"decisions.npz") as f:
    p,q,r=[f[key] for key in names]
n=len(t)
i=np.arange(n)
a,b,c=[roles[i[:,None],x//2] for x in (p,q,r)]
event=t["rule_save_on_first_training"].astype(int)
np.testing.assert_array_equal(event,t['rule_old_on_first_training'])
assert (event>=130).all()
print('events',event.min(),event.max(),event.mean())
j=np.arange(256)
assert np.all((p==q)|(j>=event[:,None]))
for key,x,y in [('P-Q',a,b),('Q-R',b,c),('P-R',a,c)]:
    print(key,'gate equal',int((x==y).all(1).sum()))
    print('blocks',[( (x[:,start:start+32]==0).mean()-(y[:,start:start+32]==0).mean() )*100 for start in range(128,256,32)])
    if key=='P-Q':
        for gap in [0,1,2,4,8,16]:
            ii=i[event+gap<256]
            response=100*((x[ii,event[ii]+gap]==0).astype(float)-(y[ii,event[ii]+gap]==0))
            print(gap,len(ii),response.mean(),response.std(ddof=1),int((response>0).sum()),int((response==0).sum()),int((response<0).sum()))
print('P > Q in score', (t['rule_save_on_score']>t['rule_old_on_score']).sum())
PY
```

</details>

<a id="scoring-replay"></a>
### GIFの再生と検査

[確認記録](results/scoring/confirm)のinputs.npz、decisions.npz、examples.npz、paired.csv、summary.jsonを使用。先頭と、主比較Dの正・負の最初を重複なしで取り出す。左からP、Q、R。マスは1室の行き先、線はその室で選ぶ前のK確率。4室おきの描画に各条件で最初に点が変わる室を加える。累積点は行動更新に渡す採点値の係数適用前の合計。ファイルの一致には同じフォントと描画環境が必要。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
out=$(mktemp -d)
root=docs/results/scoring/confirm
./scripts/run_jax.sh python scripts/replay_adaptation.py "$root" "$out/dry.gif" --index 0 --dry-run
for i in $(python3 -c "import json;print(*json.load(open('$root/summary.json'))['examples'])"); do
  ./scripts/run_jax.sh python scripts/replay_adaptation.py "$root" "$out/scoring-$i.gif" --index "$i"
done
for f in "$out"/scoring-*.gif; do cmp "$f" "docs/figures/$(basename "$f")"; done
```

<a id="adaptation"></a>
## 実験17A・17B　餌の逆転と進捗の採点順

[事前計画](experiments/phase1-adaptation.md) · [結果](RESULTS.md#adaptation) · [Aの確認設定](results/adaptation/a/confirm/prediction.md) · [Bの確認設定](results/adaptation/b/confirm/prediction.md) · [リプレイ](#adaptation-replay)

WSL2のホーム配下の未変更のcheckoutで、開発は `507b703`、確認は開発記録とテストを含む `e46dfdb` を使う。開発の再現時だけ下の `stage=confirm` を `stage=pilot` に変える。確認は保存した開発CSVと設計値の一致を要求する。各実行で台帳へ行を追加する。保存値の検算だけなら次の実行は不要。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
stage=confirm
./scripts/run_jax.sh python -m unittest discover -s tests
for s in a b; do
  ./scripts/run_jax.sh python scripts/exp17_adaptation.py "$s" --dry-run
done
logs=$(mktemp -d)
for s in a b; do
  MPLCONFIGDIR="$logs/mpl-$s" ./scripts/run_jax.sh python scripts/exp17_adaptation.py "$s" --stage "$stage" >"$logs/$s.log" 2>&1 &
  if [ "$s" = a ]; then a=$!; else b=$!; fi
done
ra=0
rb=0
wait "$a" || ra=$?
wait "$b" || rb=$?
tail "$logs/a.log" "$logs/b.log"
test "$ra" = 0 && test "$rb" = 0
```

### 保存値から主比較と区間を独立に作り直す

以下は保存記録のある版で実行する。行動記号は入口番号の2倍に左右の番号を加えた値。入口と役割の対応は組ごとに異なる。4区間の添字は0〜3。Aの身体再計算では溢れと貯蔵からの補給がなかったことを確認する。Bの予測誤差の式は前半に全入口を訪問済みで、後半にKを訪れた今回の記録に限る。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python - <<'PY'
from pathlib import Path
import numpy as np, json
eq=np.testing.assert_array_equal
for s in 'ab':
 for stage in ('pilot','confirm'):
  p=Path(f'docs/results/adaptation/{s}/{stage}')
  j=json.loads((p/'summary.json').read_text())
  t=np.genfromtxt(p/'paired.csv',names=True,delimiter=',')
  z=dict(np.load(p/'inputs.npz')); a=dict(np.load(p/'decisions.npz'))
  n=len(t); i=np.arange(n)
  eq(t['seed'],z['seed']); eq(z['seed'],i+j['seed_base']); eq(i,t['index'])
  print(s,stage,n,j['examples'],flush=True)
  assert j["status"]=="ok" and j["n"]==n
  for name,acts in a.items():
   assert acts.shape==(n,256) and acts.max()<6
   dest=z['roles'][i[:,None],acts//2]
   for code,r in enumerate('KUN'):
    counts=(dest==code).reshape(n,4,64).sum(2)
    eq(counts.sum(0),j['cells'][name]['blocks'][r])
    if r!='N':
     for b in range(4):eq(counts[:,b],t[f'{name}_{r}{b}'])
   if s=='a':
    eq(acts[:,:128],a['late' if name in ['late','flat'] else 'flip'][:,:128])
    sign=np.r_[np.full(128,0 if name in ['late','flat'] else -1),np.full(128,0 if name=='flat' else -1 if name in ['hold','stay'] else 1)]
    delta=np.array([1,-1,0])[dest]*sign*3/128
    body=6+delta.cumsum(1)
    assert body.min()>1.5625 and body.max()<9.4375
    eq(288+delta.sum(1),t[name+'_intake']);eq(body[:,-1],t[name+'_end_body']);eq(t[name+'_reserve'],2)
   else:
    eq(acts[:,:128],a['rule_save_on'][:,:128])
    if name.endswith('off'):eq(acts,a['rule_save_off'])
    if name.startswith('same'):eq(acts,a['same_save_'+name.split('_')[-1]])
    assert all((dest[:,:128]==code).any(1).all() for code in range(3))
    m=(dest[:,128:]==0).sum(1)
    assert m.min()>=1
    if name.startswith('rule'):
     train='train' in name
     expected=.75**(2*((m+int(train))//2))
     np.testing.assert_allclose(t[name+'_loss'],expected,atol=1e-7,rtol=1e-6)
     c=((.5 if train else 1)-t[name+'_loss'])/3
     print(name,'minK',m.min(),'max_C_error',np.max(abs(t[name+'_C']-c)))
     np.testing.assert_allclose(t[name+'_C'],c,atol=1e-7,rtol=0)
  def k(tag):return (t[tag+'_K2']+t[tag+'_K3'])*100/128
  def gap(tag,b):return (t[tag+'_U'+str(b)]-t[tag+'_K'+str(b)])*100/64
  if s=='a':
   eq(a['stop'],a['hold'])
   x=np.array([gap('flip',1)-gap('flat',1),k('flip')-k('stop'),-gap('flip',3)]).T
   print('paired response', (t['adaptation']-t['neutral']).mean(),(t['adaptation']-t['neutral']).std(ddof=1))
   for name in ('flip','stop','stay'):
    eq(t[name+'_reversed'],(gap(name,1)>0)&(gap(name,3)<0))
  else:
   save=k('rule_save_on')-k('rule_save_off');train=k('rule_train_on')-k('rule_train_off')
   x=np.array([save,train,save-train]).T
  rng=np.random.default_rng(170001 if s=='a' else 170002)
  means=np.vstack([x[rng.integers(0,n,(200,n))].mean(axis=1) for _ in range(100)])
  ci=np.quantile(means,[1/120,119/120],axis=0)
  for col,(name,v) in enumerate(j['primary'].items()):
   eq(t[name],x[:,col]);eq(ci[:,col],v['ci']);eq(x[:,col].mean(),v['mean']);eq((x[:,col]>0).sum(),v['positive'])
  print('verified', x.mean(0),ci,flush=True)
PY
```

<details>
<summary>事後検算　17Aの行動から選択前の確率を復元する</summary>

入口重みの計算だけを倍精度で再生する。左右で栄養差はなく、進捗は使わない。保存した行動を入力し、選択乱数で再現した入口と毎室照合。全6,656組の入口が一致し、保存した後半K平均確率との最大差は1.59×10⁻⁶未満。末尾の区間は事後に分割した記述用の正規近似で、多重性の補正はない。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python - <<'PY'
from pathlib import Path
import numpy as np
root=Path("docs/results/adaptation/a/confirm")
t=np.genfromtxt(root/"paired.csv",delimiter=",",names=True)
with np.load(root/"inputs.npz") as z:
    roles, noise = z["roles"], z["noise"][:,:,:3]
n=len(t)
rows=np.arange(n)
with np.load(root/"decisions.npz") as a:
    gate=a["flip"]//2
w=np.zeros((n,3))
e=w.copy()
b=np.zeros((n,1))
body=np.full((n,1),6.)
def drive(x):
    return (1-x/10)**2
probs=[]
for r in range(256):
    g=gate[:,r]
    p=np.exp(w)
    p/=p.sum(1,keepdims=True)
    np.testing.assert_array_equal(g,(w+noise[:,r]).argmax(1))
    probs.append(np.take_along_axis(p,roles.argsort(1),axis=1))
    e=.8*e+np.eye(3)[g]-p
    mid=body-.5625
    m=drive(body)-drive(mid)-b
    w+=1.5*m*e
    b+=.1*m
    e*=.8
    delta=np.array([1,-1,0])[roles[rows,g,None]]*(3/128 if r>=128 else -3/128)
    body=body+delta
    m=drive(mid)-drive(body)-b
    w+=1.5*m*e
    b+=.1*m
p=np.stack(probs,axis=1)
np.testing.assert_array_equal(body[:,0],t["flip_end_body"])
print("max probability discrepancy",abs(p[:,128:,0].mean(1)-t["flip_probability"]).max())
np.testing.assert_allclose(p[:,128:,0].mean(1),t["flip_probability"],rtol=0,atol=5e-5)
gap=100*(p[:,:,0]-p[:,:,1])
for start,end in [(1,64),(65,128),(129,192),(193,256),(193,224),(225,256),(256,256)]:
    d=gap[:,start-1:end].mean(1)
    print(start,end,d.mean(),d.std(ddof=1),(d>0).sum(),(d==0).sum(),(d<0).sum(),d.mean()+np.array([-1,1])*1.96*d.std(ddof=1)/np.sqrt(n))
PY
```

</details>

<details>
<summary>事後検算　17Bで実験16と同じ順番を選び直す</summary>

前半が完全に共通なので、前半の訪問回数に応じて交互の順番をそのまま続けた方の複製を各組で一つ取れる。後半の訪問状況は選別に使わない。偶奇群どうしの比較は行わない。下の区間は記述用の正規近似95%。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python - <<'PY'
import numpy as np
from pathlib import Path
t=np.genfromtxt("docs/results/adaptation/b/confirm/paired.csv",delimiter=",",names=True)
def rate(name):
    return (t[name+"_K2"]+t[name+"_K3"])*100/128
even=(t["rule_save_on_K0"]+t["rule_save_on_K1"])%2==0
on=np.where(even,rate("rule_save_on"),rate("rule_train_on"))
off=rate("rule_save_off")
same=rate("same_save_on")
def report(k,x):
    print(k,len(x),x.mean(),x.std(ddof=1),*[int((x*r>0).sum()) for r in [1,-1]],int((x==0).sum()),np.round(x.mean()+np.array([-1,1])*1.96*x.std(ddof=1)/np.sqrt(len(x)),5))
print('save-first',sum(even))
for k,x in [('on',on),('off',off),('same',same),('on-off',on-off),('on-same',on-same),('same-off',same-off)]:report(k,x)
q=np.genfromtxt("docs/results/new-rule/confirm/paired.csv",delimiter=",",names=True)
for k,x in [('on',q['recent_rule_K']),('off',q['off_rule_K']),('same',q['recent_same_K']),('on-off',q['recent_rule_K']-q['off_rule_K']),('on-same',q['recent_rule_K']-q['recent_same_K']),('same-off',q['recent_same_K']-q['off_rule_K'])]:
    report('16 '+k,x*100/128)
PY
```

</details>

<a id="adaptation-replay"></a>
### 保存履歴のGIF

[17A](results/adaptation/a/confirm)の[組0](figures/adaptation-a-0.gif)と[組1](figures/adaptation-a-1.gif)は先頭と主差2の正・負の最初を重複なしで表示。左からflip、stop、stay。[17B](results/adaptation/b/confirm)の[組0](figures/adaptation-b-0.gif)、[組1](figures/adaptation-b-1.gif)、[組3](figures/adaptation-b-3.gif)は先頭と主差3の正・負の最初。新規則の保存先行、訓練先行の順にそれぞれ進捗あり・なしを並べた。各4室で1フレーム。後半のK累積点は進捗係数を掛ける前の値。元データは各確認先の `inputs.npz`、`decisions.npz`、`examples.npz`、`paired.csv`、`summary.json`。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
out=$(mktemp -d)
for s in a b; do
  root=docs/results/adaptation/$s/confirm
  ./scripts/run_jax.sh python scripts/replay_adaptation.py "$root" "$out/dry.gif" --index 0 --dry-run
  if [ "$s" = a ]; then ids="0 1"; else ids="0 1 3"; fi
  for i in $ids; do
    name=adaptation-$s-$i.gif
    ./scripts/run_jax.sh python scripts/replay_adaptation.py "$root" "$out/$name" --index "$i"
    cmp "$out/$name" "docs/figures/$name"
  done
done
```

<a id="new-rule"></a>
## 実験16　同じ場所に規則が現れたら

[計画](experiments/phase1-new-rule.md) · [結果](RESULTS.md#new-rule) · [開発設定](results/new-rule/pilot/prediction.md) · [確認設定](results/new-rule/confirm/prediction.md)

WSL2のホーム配下のJAX環境で実行する。開発を再現する場合は `c99ebd3`、確認は開発記録を含む `6708e8f` の未変更のcheckoutで該当の段階だけ実行する。各実行で新しい台帳行を追加する。保存値だけの検算なら以下の再実行は不要。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
./scripts/run_jax.sh python scripts/exp16_new_rule.py --dry-run
./scripts/run_jax.sh python -m unittest discover -s tests
# 開発版だけ
./scripts/run_jax.sh python scripts/exp16_new_rule.py --stage pilot
# 確認版だけ
./scripts/run_jax.sh python scripts/exp16_new_rule.py --stage confirm
```

### 保存した意思決定から訪問数と予測器を復元する

以下は `a848e5f` 以降。各組の15経路を保存した [decisions.npz](results/new-rule/confirm/decisions.npz) の値は「入口番号×2＋左右の選択」で、いずれも0始まり。[inputs.npz](results/new-rule/confirm/inputs.npz) のrolesで入口をK・U・N（0・1・2）に対応させる。行動を再抽選せず、保存行動と世界から予測係数と評価例を再構成して前半Uと後半Kの外部誤差、Kの進捗合計、後半K・Uの選択数を照合する。実行時の[各室の検査](../src/fluctlight/rule_reference.py)と相補的に使う。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python - <<'PY'
from pathlib import Path
import numpy as np
from fluctlight.rule_archive import check_decisions
for stage in ('pilot','confirm'):
    root = Path("docs/results/new-rule") / stage
    rows = np.genfromtxt(root/"paired.csv", names=True, delimiter=",")
    with np.load(root/"inputs.npz") as z, np.load(root/"decisions.npz") as a:
        print(stage, check_decisions(dict(z), dict(a), rows))
PY
```

### 主比較と事後の直接比較

paired.csvの各行を単位に、2本の主要な差の差を同時に再抽出する。後者の新規則の世界で進捗ありとなしを直接比べた95%区間は事後検算である。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python - <<'PY'
import json
from pathlib import Path
import numpy as np
p=Path("docs/results/new-rule/confirm")
s=json.loads((p/"summary.json").read_text())
t=np.genfromtxt(p/"paired.csv",names=True,delimiter=",")
n=len(t)
x=100*np.column_stack([t["recent_rule_K"]-t["recent_"+w+"_K"]
                       -t["off_rule_K"]+t["off_"+w+"_K"] for w in ("same","noise")])/128
rng=np.random.default_rng(160001)
b=np.concatenate([x[rng.integers(0,n,(200,n))].mean(1) for _ in range(100)])
ci=np.quantile(b,[.0125,.9875],axis=0).T
np.testing.assert_allclose(ci,[d["ci"] for d in s["primary"].values()],rtol=0,atol=1e-12)
print("primary",x.mean(0),x.std(0,ddof=1),ci)
d=100*(t["recent_rule_K"]-t["off_rule_K"])/128
rng=np.random.default_rng(161601)
b=np.concatenate([d[rng.integers(0,n,(100,n))].mean(1) for _ in range(200)])
print("post hoc", d.mean(),d.std(ddof=1),np.quantile(b,[.025,.975]))
PY
```

[訪問の偶奇から進捗の合計を求める式](THEORY.md#rule-parity)の事後検算。offも予測器を動かし、進捗は記録する。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python - <<'PY'
import numpy as np
from pathlib import Path
p=Path('docs/results/new-rule/confirm')
t=np.genfromtxt(p/'paired.csv',names=True,delimiter=',')
with np.load(p/'inputs.npz') as z, np.load(p/'decisions.npz') as a:
    for mode in ['recent','first','sparse','off']:
        key = mode+'_rule'
        role = z['roles'][np.arange(len(t))[:,None],a[key][:,:128]//2]
        assert all((role==j).any(1).all() for j in range(3))
        visits=(role==0).sum(1)
        loss=t[key+'_Kloss']
        if mode in ('recent','off'):
            theory=(1.-0.5*(visits%2)-loss)/3
        else:
            theory=-(1-np.sqrt(loss))**2/3
        error=abs(theory-t[key+'_Kprogress'])
        print(key,len(t),error.max())
        assert error.max() < 5e-5
PY
```

<a id="new-rule-replay"></a>
### リプレイと追加の比較図

[確認記録](results/new-rule/confirm)の全行動と、選出組の [examples.npz](results/new-rule/confirm/examples.npz) を使う。選び方は事前指定の先頭と主差1が正・負のそれぞれ最初の組。進捗なしの世界差は全組0。[組0](figures/new-rule-0.gif)は先頭かつ負の最初、[組1](figures/new-rule-1.gif)は正の最初。3列ともrecentで、左から変化なし、新規則、雑音。4室ごとに描画し、下段に全256室の選択を表示する。曲線は選択前のKの確率、予測誤差は各室後のKの外部期待二乗誤差。後半の比較対象を変えるため、129室目には行動が同じでも誤差が異なりうる。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
out=$(mktemp -d)
root=docs/results/new-rule/confirm
./scripts/run_jax.sh python scripts/replay_new_rule.py "$root" "$out/dry.gif" --index 0 --dry-run
for i in 0 1; do
  ./scripts/run_jax.sh python scripts/replay_new_rule.py "$root" "$out/new-rule-$i.gif" --index "$i"
  cmp "$out/new-rule-$i.gif" "docs/figures/new-rule-$i.gif"
done
```

追加の比較図は `c220f11` 以降で描画できる。主比較図は各実行で作成される。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
./scripts/run_jax.sh python - <<'PY'
import json
from pathlib import Path
from fluctlight.rule_plot import plot_contrast
s = json.loads(Path('docs/results/new-rule/confirm/summary.json').read_text())
plot_contrast(s, '/tmp/new-rule-contrast.png')
PY
```

<a id="dual"></a>
## 実験15A・15B　空腹と予測の上達

[計画](experiments/phase1-dual.md) · [結果と判定](RESULTS.md#dual) · [15A確認の設定](results/dual/a/confirm/prediction.md) · [15B探索の設定](results/dual/b/explore/prediction.md)

WSL2のホーム配下の作業場所で、開発は `143f464`、本実行は開発記録を含む `f3dba1b` の未変更の状態から、該当する段階の行だけを使う。開発で各128組、本実行は各512組。GPU使用量を別々に測るため実行は一つずつ行う。各再実行では台帳に行が増える。保存済みデータだけを確認する場合は下の検算に進む。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
./scripts/run_jax.sh python scripts/exp15_dual.py a --dry-run
./scripts/run_jax.sh python scripts/exp15_dual.py b --dry-run
./scripts/run_jax.sh python -m unittest discover -s tests
# 開発版
./scripts/run_jax.sh python scripts/exp15_dual.py a --stage pilot
./scripts/run_jax.sh python scripts/exp15_dual.py b --stage pilot
# 本実行版
./scripts/run_jax.sh python scripts/exp15_dual.py a --stage confirm
./scripts/run_jax.sh python scripts/exp15_dual.py b --stage explore
```

### 保存値から主比較を再計算する

本実行後に記録を収録した版（`6ef0362` 以降）で実行する。[A](results/dual/a/confirm/paired.csv)・[B](results/dual/b/explore/paired.csv)とも独立単位はCSVの1行。両主差の区間は各97.5%。最後にBの危険ありの生存差も、事後の95%区間として別に計算する。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python - <<'PY'
import json
from pathlib import Path
import numpy as np
for key in ('a/pilot', 'b/pilot', 'a/confirm', 'b/explore'):
    p = Path('docs/results/dual') / key
    s = json.loads((p/'summary.json').read_text())
    t = np.genfromtxt(p/'paired.csv', delimiter=',', names=True)
    n = len(t)
    if key.startswith('a'):
        x = 100*np.column_stack([
            t['hunger_signal_high'] - t['hunger_signal_low']
            - t['off_signal_high'] + t['off_signal_low'],
            t['hunger_signal_alive'] - t['off_signal_alive']])
    else:
        x = 100*np.column_stack([
            (t['progress_equal_U'] - t['progress_equal_'+ref]
             - t['off_equal_U'] + t['off_equal_'+ref])/64 for ref in 'NK'])
    rng = np.random.default_rng(s['bootstrap_seed'])
    means = np.concatenate([x[rng.integers(0,n,(500,n))].mean(1)
                            for _ in range(40)])
    ci = np.quantile(means, [.0125,.9875], axis=0).T
    np.testing.assert_array_equal(x, np.column_stack([t[k] for k in s['primary']]))
    np.testing.assert_allclose(ci, [r['ci'] for r in s['primary'].values()],
                               rtol=0, atol=1e-12)
    print(key, x.mean(0), x.std(0,ddof=1), ci)
    if key == 'b/explore':
        for mode in ('progress','error'):
            x = 100*(t[mode+'_risk_alive']-t['off_risk_alive'])
            rng = np.random.default_rng(151515)
            means = np.concatenate([x[rng.integers(0,n,(500,n))].mean(1)
                                    for _ in range(40)])
            print(mode, np.quantile(means,[.025,.975]))
PY
```

### 習得時点の選び方を検査する

等量世界でのU到達室番号は1始まり。まず到達室を前に含む事前指定の8室ずつ、次に同じ組で到達室を除いた7室ずつを集計する。後者と選択確率の集計は事後検算。出力は各条件の16室ごとの訪問数・平均選択確率と、訪問指標・選択確率それぞれについて対象組数、前後の合計、後−前の平均と標本SD（pt）、正・同・負の数。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python - <<'PY'
import numpy as np
from pathlib import Path
p=Path('docs/results/dual/b/explore')
t=np.genfromtxt(p/'paired.csv',delimiter=',',names=True)
z=np.load(p/'inputs.npz')
i=np.arange(len(t))
for mode in ('progress','off','fixed','error'):
 d=np.load(p/f'traces_{mode}.npz')
 u=z['roles'][i[:,None],d['equal_gate']]==1
 prob=d['equal_probs'][i,:,np.argmax(z['roles']==1,axis=1)].astype(float)
 print(mode,'counts',u.reshape(-1,4,16).sum((0,2)),'p',prob.reshape(-1,4,16).mean((0,2)))
 h=t[mode+'_equal_mastered'].astype(int)
 ok=(h>=8)&(h<=56)
 assert np.all(u.cumsum(1)[i[ok],h[ok]-1]==6)
 for v in (u,prob):
  block=v[i[ok,None],h[ok,None]+np.arange(-8,8)]
  for a,b in ((block[:,:8],block[:,8:]),(block[:,:7],block[:,8:15])):
   diff=100*(b.mean(1)-a.mean(1))
   print(len(diff), a.sum(), b.sum(), diff.mean(), diff.std(ddof=1),
         (diff>0).sum(),(diff==0).sum(),(diff<0).sum())
PY
```

<a id="dual-replay"></a>
### 保存した各室の履歴からGIFを作る

`69be49e` 以降に再生コード、`01696d0` 以降に比較用GIFがある。各条件の `traces_*.npz` と組ごとの `inputs.npz` を使う。1コマは1室の終了時点。残量は身体＋貯蔵。死亡後の空欄は未行動を表す。選択基準は事前計画で固定。組番号は0始まりで、先頭と、生死が割れた両方向の最初の組を選ぶ。

- [15A・予告あり](results/dual/a/confirm)。身体入力あり、なしの順。[先頭0](figures/dual-a-0.gif)、[入力ありだけ生存177](figures/dual-a-177.gif)、[入力なしだけ生存278](figures/dual-a-278.gif)。
- [15B・危険あり](results/dual/b/explore)。進捗あり、なし、誤差報酬の順。[先頭0](figures/dual-b-0.gif)が最初の進捗ありだけ生存の組を兼ねる。[組21](figures/dual-b-21.gif)は最初の進捗あり死亡・なし生存。誤差報酬の生死は選出に使わない。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
out=$(mktemp -d)
for row in "a confirm 0 177 278" "b explore 0 21"; do
  set -- $row
  s=$1
  root=docs/results/dual/$1/$2
  shift 2
  ./scripts/run_jax.sh python scripts/replay_dual.py "$root" "$out/dry.gif" --index 0 --dry-run
  for i in "$@"; do
    ./scripts/run_jax.sh python scripts/replay_dual.py "$root" "$out/dual-$s-$i.gif" --index "$i"
    cmp "$out/dual-$s-$i.gif" "docs/figures/dual-$s-$i.gif"
  done
done
```

同じ環境では5本とも再生成したバイト列が一致した。フォント等が異なる環境では表示も照合する。

<a id="paid-cue"></a>
## 実験14　有料観察と記号の利用

[計画](experiments/phase1-paid-cue.md) · [結果](RESULTS.md#paid-cue) · [開発設定](results/paid-cue/pilot/prediction.md) · [確認設定](results/paid-cue/confirm/prediction.md)

WSL2ネイティブでJAX環境を使用。開発は `795b4d6`、確認は開発データ込みの `78b90db`。各版の清潔なcheckoutで該当する段階だけ実行する。再実行では新しい台帳行が追加される。最初の確認と合算しない。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
./scripts/run_jax.sh python scripts/exp14_paid_cue.py --dry-run
./scripts/run_jax.sh python -m unittest discover -s tests -p test_paid_cue.py
# 開発版
./scripts/run_jax.sh python scripts/exp14_paid_cue.py --stage pilot
# 確認版
./scripts/run_jax.sh python scripts/exp14_paid_cue.py --stage confirm
```

### 保存した履歴だけで主比較を再計算

[入力](results/paid-cue/confirm/inputs.npz)には栄養側target、対応符号code、記号signal・random、二択乱数noiseとseedがある。各tracesファイルは世界名＋項目名で組×室の順。lookは1が観察、0が直行、−1が未到達。sideは右1・左0・未選択−1。extraは実際の追加支出。重みは室の終了時点。以下は新規の実験を伴わない。

```bash
./scripts/run_jax.sh python - <<'PY'
from pathlib import Path
import numpy as np
p = Path('docs/results/paid-cue/confirm')
t = np.genfromtxt(p/'paired.csv', names=True, delimiter=',')
with np.load(p/'inputs.npz') as f:
    code = f['code']
q = []
with np.load(p/'traces_learn.npz') as f:
    a,b = f['signal_look'],f['random_look']
    for k in ('signal','random'):
        w = f[k+'_weights'][:,3].astype(float)
        q.append(np.mean([1/(1+np.exp(-y*(w[:,1]+y*code*w[:,2]))) for y in (-1,1)],axis=0))
common = (a>=0)&(b>=0)
delta = np.where(common,a-b,0).sum(1)
x = np.column_stack([(q[0]-q[1])*100,delta*100/32])
np.testing.assert_allclose(x,np.c_[t['use_pt'],t['look_pt']],rtol=0,atol=1e-12)
rng = np.random.default_rng(140918)
boot = np.concatenate([x[rng.integers(len(t),size=(500,len(t)))].mean(1) for _ in range(40)])
print(x.mean(0),x.std(0,ddof=1),np.quantile(boot,[.0125,.9875],axis=0))
print((x>0).sum(0),(x==0).sum(0),(x<0).sum(0))
print(np.flatnonzero(delta>0)[0],np.flatnonzero(delta<0)[0])
PY
```

<a id="paid-cue-replay"></a>
### 実験14のリプレイ

[保存履歴](results/paid-cue/confirm/traces_learn.npz)の先頭[組0](figures/paid-cue-0.gif)、主比較の観察差が正になる最初の[組31](figures/paid-cue-31.gif)、負になる最初の[組137](figures/paid-cue-137.gif)を採用。各室の摂食前と後を表示する。観察が分かれると一時停止。栄養側は摂食後の解説用で、個体は見られない。表示の身体＋貯蔵は摂食前なら入室・観察費用を引いた値、摂食後なら室の終了値。棒の上限は70。フォントとPillowの版が違えば描画は変わりうる。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
d=docs/results/paid-cue/confirm
./scripts/run_jax.sh python scripts/replay_paid_cue.py "$d" /tmp/paid-cue.gif --index 0 --dry-run
for i in 0 31 137; do
  ./scripts/run_jax.sh python scripts/replay_paid_cue.py "$d" "/tmp/paid-cue-$i.gif" --index "$i"
  cmp "/tmp/paid-cue-$i.gif" "docs/figures/paid-cue-$i.gif"
done
```

[ラッパー](../scripts/run_jax.sh) が `src/` を Python の検索先に追加し、JAX 読み込み前に `XLA_PYTHON_CLIENT_PREALLOCATE=false` を設定します。依存関係は [JAX 用の定義](../envs/jax/pyproject.toml) と [固定したバージョン](../envs/jax/uv.lock) を参照してください。

## 2　短い動作確認

```bash
./scripts/run_jax.sh python scripts/check_env.py --backend jax
./scripts/run_jax.sh python -m unittest discover -s tests
./scripts/run_jax.sh python scripts/exp03_phase0.py --dry-run
./scripts/run_jax.sh python scripts/exp01_pymdp_tmaze.py --dry-run
./scripts/run_jax.sh python scripts/exp02_flow_lenia.py --dry-run
```

- [環境検査](../scripts/check_env.py) は研究機の機種名まで照合します。別の GPU では機種名の検査で停止する場合があります。実験スクリプト自体も GPU を要求します。
- T字迷路では A の学習と D の持ち越しを切った経路も検査します。Flow-Lenia では6ステップ分の状態の有限性などを調べます。
- Phase 0 の `--dry-run` は2ステップ実行し、配列形状・型・JAX のピーク使用量を表示します。どの実験も短い検査では台帳に記録しません。

## 3　保存済みの条件で本実行する

以下は別々に実行できます。結果は新しい実行IDで保存され、台帳に行が増えます。過去の実行IDを再利用しないでください。

```bash
./scripts/run_jax.sh python scripts/exp03_phase0.py

./scripts/run_jax.sh python scripts/exp01_pymdp_tmaze.py \
  --num-seeds 10 --num-trials 40 --reversal-trial 21

./scripts/run_jax.sh python scripts/exp02_flow_lenia.py \
  --grid-size 128 --maint-steps 200 --recover-steps 300 \
  --seeds 42,0,1,2,3,4,5,6,7,8 --init-noise 0.05
```

**Phase 0** の参照コミットは [9311646](https://github.com/johukku/fluctlight-lab/commit/9311646) です。`runs/` 以外に未コミットの変更があると本実行は停止します。スクリプトが [事前予測](experiments/phase0-protocol.md) を実行先に複写し、シード0〜9を各40ステップ検査します。

[集計JSON](results/phase0/summary.json) の `checks` で7項目の `passed` とシード別の死亡時点を、[時系列CSV](results/phase0/trace.csv) で両条件の身体・貯蔵・ドライブを照合してください。初回の JAX ピークは 96.04 MiB、ホスト最大 RSS は 877.73 MiB、実行時間は 7.07 秒でした。

T字迷路の `--no-ablation` は切り分けを省くため、再現時には指定しません。Flow-Lenia の先頭シードが代表例の画像と動画に使われます。

| 比較するもの | T字迷路 | Flow-Lenia |
|---|---|---|
| 参照コミット | [d21896b](https://github.com/johukku/fluctlight-lab/commit/d21896b) | [5324e14](https://github.com/johukku/fluctlight-lab/commit/5324e14) |
| 保存済みの集計 | [tmaze.json](results/tmaze.json) | [flow-lenia.json](results/flow-lenia.json) |
| 最初に見る値 | `ablation` の各条件の `reward_recovery_trials` | `flow_lenia_across_seeds` の `sim_t_lesion` と `sim_t_end` |
| 当時のJAXピーク / 所要時間 | 256.01 MB / 181.17 秒 | 96.57 MB / 46.38 秒 |

実測時間とピーク値は当時の環境の記録です。完全に同じコードを調べる場合は、未保存の作業がない別のクローンで、対象のコミットに `git switch --detach` してから環境を用意してください。

## 4　結果を追跡する

- [実行台帳](../runs/registry.csv) で `exp_id` と `git_commit` を確認します。実行別の `runs/<exp_id>/` はローカルに生成されます。
- `summary.json`、試行別または時刻別の CSV、図（Phase 0 は `trial.png`、旧実験は `figures/`）を一緒に見ます。台帳のローカル出力パスに対応する公開図は [結果ページ](RESULTS.md) にあります。
- 新しい研究仮説を試す場合は、[共同研究の手順](../AGENTS.md) に沿って実行前に予測と棄却条件を記録します。失敗や中断も記録し、既存の台帳行を消しません。

PyTorch の比較実験を行う場合だけ、別の `envs/torch` と [専用ラッパー](../scripts/run_torch.sh) を使います。ここに挙げた4件の再現に PyTorch は不要です。

## 5　初回実験の個体を2Dで見る

[シード0のGIF](figures/phase0.gif) は [公開CSV](results/phase0/trace.csv) の各時点を1コマずつ描いています。緑の円の面積は身体の残量、黄色い粒はその時点で取り込んだ餌の量です。粒の配置は表示用です。個体の位置は初回実験の仕様どおり左上に固定しています。

シードを0〜9から選んで再生用のGIFを作れます。日本語フォントのパスは環境に合わせて変更してください。実験の再実行は不要です。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
./scripts/run_jax.sh python scripts/replay_phase0.py /tmp/phase0.gif --seed 0
```

本実行で日本語の折れ線図も作る場合は、実行前に `LAB_JP_FONT` を設定します。初回の折れ線図では `YuGothM.ttc` を使いました。

## 6　指定した経路を歩く一体を再生する

[初回の設定](experiments/phase1-first-steps.md) は決定論的な1世界です。実行環境とルートは第1節に従います。コードと事前予測をコミットした状態で行ってください。

```bash
./scripts/run_jax.sh python -m unittest discover -s tests -v
./scripts/run_jax.sh python scripts/exp04_first_steps.py --dry-run
./scripts/run_jax.sh python scripts/exp04_first_steps.py
```

実行時に表示される `runs/<exp_id>/` 下の `trace.csv` が新しい記録です。公開済みの記録を再生するだけなら、次の2コマンドで足ります。日本語フォントは手元の環境に合わせます。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
./scripts/run_jax.sh python scripts/replay_phase1.py docs/results/phase1/trace.csv /tmp/phase1.gif
```

行動番号は0から順に上・右・下・左・摂食要求です。初期行の行動欄は空で、死亡後は入力を無視します。末尾に `--dry-run` を付けると最初の2コマだけをメモリ上に描きます。好奇心の数理例は単体テストに含まれ、移動する個体の報酬には使っていません。

<a id="forager"></a>

## 7　局所観測で動く個体と固定反射を比べる

[実験05](RESULTS.md#forager) の通常実行は0〜9、`--replicate` は10〜39を使う。どちらも全7条件を実行する。元の方策・パラメータは共通。Linux のリポジトリでコミット後に実行する。

```bash
./scripts/run_jax.sh python -m unittest discover -s tests
./scripts/run_jax.sh python scripts/exp05_forager.py --dry-run
./scripts/run_jax.sh python scripts/exp05_forager.py
./scripts/run_jax.sh python scripts/exp05_forager.py --replicate --dry-run
./scripts/run_jax.sh python scripts/exp05_forager.py --replicate
```

`trace.csv` は1行1手。死亡手は行動を含み、以後は −1。`probe` と重みは更新後、`p_eat` は行動前。`food.npy` は昇順シードの初期配置。公開分の再生はCPUと日本語フォントだけでよい。シードを変える場合、0〜9には pilot、10〜39には replication を指定する。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
./scripts/run_jax.sh python scripts/replay_forager.py docs/results/forager/pilot /tmp/seed7.gif --seed 7
./scripts/run_jax.sh python scripts/replay_forager.py docs/results/forager/replication /tmp/seed23.gif --seed 23
```

事後の一手の切替と、その後の乱数だけを128通りに変える検査は次の順に行う。前者のコマンドは保存済みの診断と比較する集計値を表示する。

```bash
./scripts/run_jax.sh python -c "import sys; sys.path.insert(0,'tests'); from test_forager_branch import branch_totals; print(branch_totals())"
./scripts/run_jax.sh python scripts/exp05_suffix.py --dry-run
./scripts/run_jax.sh python scripts/exp05_suffix.py
```

<a id="readout"></a>
## 実験06　足元が空のときの摂食バイアス

[事前計画](experiments/phase1-readout.md)と[結果](RESULTS.md#readout)。実測時のソースは `f70cd58`。再生用の対応は結果の記録時に追加した。WSL2のホーム配下、変更のない状態で実行する。以下の本実行は新しい台帳行を作る。

```bash
./scripts/run_jax.sh python -m unittest discover -s tests
./scripts/run_jax.sh python scripts/exp06_readout.py --dry-run
./scripts/run_jax.sh python scripts/exp06_readout.py
```

保存済みの2例だけを再生するには、本実行を省き次を使う。左が通常、右が空マスで読み出し停止。初めて行動が分かれる手で1.8秒止まる。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
for seed in 20101 20105; do
  ./scripts/run_jax.sh python scripts/replay_forager.py docs/results/readout "/tmp/readout-$seed.gif" --readout --seed "$seed"
done
```

事後集計を保存済み履歴から再計算する。最初の不一致は行動番号で判定する。履歴の重みは更新後なので、直前の手を参照する。

```bash
./scripts/run_jax.sh python - <<'PY'
import numpy as np
from fluctlight.forager_metrics import paired_stats
with np.load("docs/results/readout/traces.npz") as data:
    a, b = data["learn_action"], data["learn_cut_action"]
    i = np.flatnonzero((a != b).any(axis=1))
    t = (a != b)[i].argmax(axis=1)
    assert (t > 0).all()
    empty = ~data["learn_seen_here"][i, t]
    w = data["learn_weights"][i, t-1, 3]
    print("different paths, first divergence on empty cell", len(i), empty.sum())
    for x in (a, b):
        miss = empty & (x[i, t] == 4)
        print("misses, negative, positive", miss.sum(), (w[miss]<0).sum(), (w[miss]>0).sum())
    print(paired_stats(data["learn_eaten"].sum(1) - data["reflex_eaten"].sum(1)))
PY
```

<a id="feedback"></a>
## 実験07　初期固定・倍率固定・本人と別個体の信号

[事前計画](experiments/phase1-feedback.md)と[結果・訂正](RESULTS.md#feedback)。実行時は `4eccf7b`。本実行のたびに台帳行を追加する。WSL2ホームのクリーンな作業ツリーで行う。

```bash
./scripts/run_jax.sh python -m unittest discover -s tests
./scripts/run_jax.sh python scripts/exp07_feedback.py --dry-run
./scripts/run_jax.sh python scripts/exp07_feedback.py
```

開発地図の成績を `development.csv`、選択した倍率を `scale.json` に保存してから確認用入力を生成する。`paired.csv` の1行が独立した地図1枚。`traces.npz` のキーは条件と列名をつないだもの（例 `C_action`）。手の添字は0始まりで、死亡手までは行動あり、死後は−1。`donors.npz` の `sources` と `signal` はDの生死によらず96手分の供給予定。`lengths` は供給候補の行動数、未使用は−1。Dの `modulator` は実際に掛けた値で、死亡後は0。本人の変調は生前の `reward` から直前の `baseline`（初手は0）を引けば復元できる。

結果の公開時に追加した4画面表示は、保存済みデータから再生できる。供給元は描画しない。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
./scripts/run_jax.sh python scripts/replay_forager.py docs/results/feedback /tmp/feedback-40000.gif --feedback --seed 40000
```

<a id="exp27"></a>
## 実験27　保存した行動から往復と予測の点を検算する

[計画](experiments/phase1-return.md) · [開発と変更](experiments/phase1-return-execution.md) · [結果](RESULTS.md#exp27) · [台帳](../runs/registry.csv) · [公開データ](results/return/)

WSLのホーム下にあるリポジトリのルートで実行する。確認の種を使い直さない。[再集計用スクリプト](../scripts/report_return.py)は保存済みの行動を使い、選択を新たに抽選しない。引数なしなら保存値の集計、`--audit` で行動に沿った再計算、`--draw` で比較図と2本のGIFを生成する。描画にはWSLから読める `/mnt/c/Windows/Fonts/meiryo.ttc` と `meiryob.ttc` が要る。描画を省いても数値を照合できる。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python scripts/report_return.py --dry-run
d=$(mktemp -d)
./scripts/run_jax.sh python scripts/report_return.py --audit "$d/audit.json" --draw "$d/figures"
cmp docs/results/return/audit.json "$d/audit.json"
diff -qr docs/results/return/figures "$d/figures"
```

同じ環境で[再集計](results/return/audit.json)と[3ファイル](results/return/figures/)がバイト単位で一致した。別の浮動小数点環境・フォント版では丸めや画像が異なる可能性がある。記録の軸は世界・条件（なし、全体、外界、身体）・手。各 `records/*.npz` は餌、評価割当、行動と各手の保存値、`units.npz` は世界別の集計。`summary.json` は主判定と実行情報。`runs` の `prediction.md` は[事前計画](experiments/phase1-return.md)に実行設定を添えた原本。公開用の写しには `.txt` を付け、相対リンクを別の場所で解釈させず本文を保った。図は確認の最初の14手を使用し、開始時を含む15枚。主差が平均に最も近い組と絶対差最大の組を選び、同点なら小さい種を優先した。

| 用途 | 実行ID | 実行版 | 世界数 | 秒 | VRAM / ホスト最大RSS（MiB） |
|---|---|---|---:|---:|---:|
| [動作確認](results/return/smoke/summary.json) | exp27_smoke_20261227_222446 | `8ece479` | 8 | 3.7885 | 256.002 / 1,101.64 |
| [開発](results/return/dev/summary.json) | exp27_dev_20261227_222458 | `ade32a3` | 512 | 10.2006 | 330.307 / 1,332.38 |
| [確認](results/return/confirm/summary.json) | exp27_confirm_20261227_222656 | `8f4b90d` | 4,096 | 48.1789 | 330.307 / 1,320.81 |

2026年12月27日、WSLのJAX環境、RTX 3060 Ti、float32、TF32無効。計画版 `55f4a00c9b253f77a2c8dba572cc3530a445559d` は13:21:52 UTC（56955671859）、確認版 `8f4b90de857edde5ad043def8a32c1bbefcd57a4` は13:26:37 UTC（56956272013）に[GitHubが受領](results/return/confirm/receipt.json)。対象ref、完全SHA、祖先関係、計画と910ファイルを照合し、13:26:56 UTCに確認を開始。リポジトリに追加した図・集計用コードは確認後のもの。

**[確認済み・自己検算]** [NumPyでの再生](../src/fluctlight/return_audit.py)では、位置・身体・貯蔵・摂取・生死の差はゼロ。点の最大絶対差は3.33×10⁻⁸未満、方策重みは4.54×10⁻⁷未満。各手の方策の更新は直前の保存重みを使う。初期値から別精度の方策で自由行動を生成し直す検査は含まない。[Gemini Neonの別計算](../src/fluctlight/return_check.py)をAstraが点検・実行し、全4,096世界×4条件の位置と往復数が一致。基準値の最大差は9.57×10⁻⁹未満。外部査読の受領後の点検は[別記](#return-review)。

[実験27の単体テスト](../tests/test_return_score.py)7件、採餌10件、観測7件、好奇心の循環2件を通した。指定行動での検査は介入ありの実装検査。台帳の3実行はすべて自由行動。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
for pattern in 'test_return_score.py' 'test_forager*.py' 'test_observer*.py' 'test_curiosity_cycle.py'
do
  ./scripts/run_jax.sh python -m unittest discover -s tests -p "$pattern" -v || exit 1
done
```

<a id="return-review"></a>
### 実験27の査読後の再集計

2026年12月27日、Carbonの査読を受領した。[事後の点検](experiments/phase1-return-review.md)に使った[スクリプト](../scripts/review_return.py)はCPUで確認の保存値を読む。初めの14手を対象とし、新たな選択は生成しない。身体と貯蔵の2出力の更新を、行列と入力の内積による二通りで照合し、保存した点の内訳とも比べる。位置の移動、摂取、世界別の機会数と往復数も照合する。台帳の追加や主判定の書き換えはない。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python scripts/review_return.py --dry-run
d=$(mktemp -d)
./scripts/run_jax.sh python scripts/review_return.py > "$d/review.json"
cmp docs/results/return/review.json "$d/review.json"
```

[保存値](results/return/review.json)の `first_by_step` は第1〜14手の初分岐数、末尾は14手まで行動が一致した組数。別の計算環境では浮動小数点の末尾が異なる可能性がある。

<a id="return-audit"></a>
## 実験08の事後点検　往復と初見の餌

[再集計の結果](RESULTS.md#returns) · [同じ正解と独立な正解の差](THEORY.md#return-score)

WSLのネイティブ領域で、現在のリポジトリのルートから次を実行する。保存済みの08の行動と予測器を使う。確認実行のコマンドは使わない。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
./scripts/run_jax.sh python scripts/audit_observer_returns.py --dry-run
./scripts/run_jax.sh python scripts/audit_observer_returns.py
./scripts/run_jax.sh python -m unittest discover -s tests -p 'test_observer*.py' -v
```

- 入力は [08の確認記録](results/observer/confirm/) の `traces.npz`、`snapshots.npz`、`audit.npz`、`probes.npz`。保存した行動別の行列から、各学習手の直前と直後の評価損失を再計算する。CPU・NumPy、乱数の生成なし。最初の14手と最大96手を分ける。
- `ABAB` は評価保存手を含む全窓、`return` は三手目が更新用、`held return` はさらに一手目が評価用、`held first-edge return` はさらに一手目に初見の餌マスがある場合。`pair` と `pair_fresh` は対応する一手目の初見部分だけ。全世界の累積への寄与と、機会があった世界だけの集計を区別する。
- `C` は全成分、`first` は評価時に初見だった通常の餌マス、`fresh` はその正解だけを独立とした期待値。`adjusted` は `C−first+fresh`。本人にこの値を与えていない。別のテストで保存行列を使わず14手を再計算する。

<a id="observer"></a>
## 実験08　14手後の予測と左右の対応

[事前計画](experiments/phase1-observer.md) · [判定と限界](RESULTS.md#observer) · [実行コード](../scripts/exp08_observer.py) · [開発用](results/observer/pilot/) · [確認用](results/observer/confirm/)

WSL2ホームのクリーンなツリーで、実験07と同じJAX環境を使う。開発用は `06ae0ea`、確認用は `0ccb2f8`。両方を再現する場合はそれぞれ独立したクリーンなチェックアウトを使う。本実行ごとに台帳が更新され、未コミットの変更があれば次の本実行は停止する。確認用はGitで共有した開発用の `summary.json` から地図数を読む。再現用の再実行を新規の確認標本には数えない。

```bash
./scripts/run_jax.sh python -m unittest discover -s tests
./scripts/run_jax.sh python scripts/exp08_observer.py --dry-run
# 開発用のみ（06ae0ea）
./scripts/run_jax.sh python scripts/exp08_observer.py --pilot
```

```bash
# 確認用のみ（0ccb2f8）
./scripts/run_jax.sh python scripts/exp08_observer.py --confirm
```

- `inputs.npz` に初期餌と行動乱数、`traces.npz` に全手の行動、全餌マス、本人の観測 `obs`、行動前の `prediction`、直後の `target`。`action >= 0` は死亡手を含む有効行。`split=True` は評価保存専用。死亡後の予測欄は採点しない。
- `snapshots.npz` は行動別の更新後行列。各地図にゼロの `(5,21,20)` を用意し、`rows, times, values` の順で `W[row, action[row,t]] = value` と置き換える。`times <= 13` までが14手後。評価保存と死亡後は持ち越す。全手で復元を照合済み。
- `audit.npz` の `input_ids, target_ids` は地図内で「最終変化手×256＋行×16＋列」、盤外は−1。`kinds` は−1が死亡後、0から順に盤外・重なり・摂食中央・初見・再訪。`progress` は更新、`exchange` は評価集合追加の寄与。`valid_eval` が0の手は採点不能。`redrawn` は初見だけを抽出して使う。
- `probes.npz` の行は地図、列はRR・RL・LR・LL。`truth` と各予測の差を二乗して行内平均を取り、`prior` の損失から `observer` の損失を引くと `paired.csv` の `gain`。`summary.json` の `components.internal.moved` は移動を選択した回数で、壁で止まった場合を含む。実移動は開始点(8,8)を先頭に補って座標の変化を数える。

保存したCSVから[個体ごとの事後分析図](results/observer/confirm/directions.png)を描く場合は、図を追加した版で次を使う。フォントは環境に応じて差し替える。

```bash
./scripts/run_jax.sh python - <<'PY'
from pathlib import Path
from fluctlight.observer_plot import plot_directions
plot_directions(Path("docs/results/observer/confirm"), "/mnt/c/Windows/Fonts/meiryo.ttc")
PY
```

<a id="transfer"></a>
## 実験09　経験後の重みの移植

[事前計画](experiments/phase1-transfer.md) · [実行コード](../scripts/exp09_transfer.py) · [結果](RESULTS.md#transfer)

WSL2ホームのクリーンなリポジトリで実行する。開発用は `79fbd23`、確認用は `a3a12f7`。台帳が変わるため両方の再現には各版のクリーンな作業場所を使う。確認版はコミット済みの[開発用集計](results/transfer/pilot/summary.json)からKを読む。再実行は新しい標本に数えない。

```bash
git status -sb
git log -1 --oneline
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
./scripts/run_jax.sh python -m unittest discover -s tests
./scripts/run_jax.sh python scripts/exp09_transfer.py --dry-run
# 開発版のみ
./scripts/run_jax.sh python scripts/exp09_transfer.py --pilot
# 確認版のみ
./scripts/run_jax.sh python scripts/exp09_transfer.py --confirm
```

[開発用](results/transfer/pilot/)・[確認用](results/transfer/confirm/)とも、`inputs.npz` の source が元シード、replicate が0始まりの反復番号、seed が評価シード。W・V・Gが実際の重み、foods・noisesが3条件共通の入力。`traces.npz` の `W_eaten` 等を各行で全手合計すれば `paired.csv` の各条件列になる。差を元シードごとに平均してから比較する。開発用はこの平均の前の8枚のばらつきも使う。区間は [transfer.py](../src/fluctlight/transfer.py) の compare で再計算できる。

実験09のリプレイは、保存済みの確認用入力と全履歴からCPUで描画する。追加の学習やシミュレーションは行わない。描画機能を追加した `b6e0970` 以降で、`--seed` に実験07の元シードを渡す。各組で行動が最初に分かれた手を長く表示する。40000〜40002は確認用の先頭3枚。40026は、3条件の総摂取が全て異なりWが最多となる最初の例を事後に選んだ。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
for s in 40000 40001 40002 40026; do
  ./scripts/run_jax.sh python scripts/replay_forager.py docs/results/transfer/confirm "/tmp/transfer-$s.gif" --transfer --seed "$s"
done
```

<a id="sharing"></a>
## 実験10　接近係数の共有・半速・分離

[事前計画](experiments/phase1-sharing.md)と[確認結果](RESULTS.md#sharing)。WSL2ホームのクリーンな版で行う。開発版は `9154eac`、確認版は `61a40d7`。各実行は台帳を更新する。確認版は[開発の保存集計](results/sharing/pilot/summary.json)から組数を再計算する。

```bash
git status -sb
git log -1 --oneline
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
./scripts/run_jax.sh python -m unittest discover -s tests
./scripts/run_jax.sh python scripts/exp10_sharing.py --dry-run
# 開発版のみ
./scripts/run_jax.sh python scripts/exp10_sharing.py --stage pilot
# 確認版のみ
./scripts/run_jax.sh python scripts/exp10_sharing.py --stage confirm
```

[確認用](results/sharing/confirm/)の `inputs.npz` の `snapshot_D` は `traces.npz` の `train_D_weights[:,13,:]` に一致する。第0列は足元が空の接近、第6列は餌上の接近。SとHは両列同値。各条件の `eval_D_eaten` 等を手方向に合計し、[各組の表](results/sharing/confirm/paired.csv)と照合する。D−S、D−Hを組ごとに作り、[compare](../src/fluctlight/sharing.py)で同じ行を再抽出する。行動列の一致は `eval_D_action` 等を死亡後の−1も含め全96列で比較する。係数の図は保存集計から凡例の位置と見出しを調整して再描画した。

<a id="sharing-replay"></a>
### 実験10のリプレイ

左からS（共有）、H（接近の学習率だけ半分）、D（分離）。14手後の重みを移した評価用複製の履歴を同時に再生する。足元が空のときと餌の上にいるときの接近係数を各列の上に表示し、各ペアの行動が初めて分かれる手で一時停止する。組番号は確認用CSVの0始まりの番号。先頭3組に加えて勝敗の例を事後に2組選んだ。結果の判定には全256組を使った。

| 組 | 選び方 | S 共有 | H 共有・半速 | D 分離 | 最初の分岐 |
|---:|---|---:|---:|---:|---|
| [0](figures/sharing-14000000.gif) | 先頭 | 24 | 24 | 24 | なし |
| [1](figures/sharing-14000001.gif) | 2番目・未摂食 | 0 | 0 | 0 | なし |
| [2](figures/sharing-14000002.gif) | 3番目 | 9 | 9 | 9 | なし |
| [12](figures/sharing-14000012.gif) | 3条件の摂取量が全て異なりDが最多の最初の組 | 27 | 33 | 54 | 11手目にS、33手目にHとDが分岐 |
| [36](figures/sharing-14000036.gif) | Dが両対照を下回る最初の組 | 27 | 27 | 24 | 7手目にDが分岐 |

入力は `exp10_confirm_20261216_183005`（`61a40d7`）の保存履歴。学習seedを指定する。評価seedは同じ行の `eval_seed`。最初のフレームは行動前、以後は各手の終了時点で、全員死亡または96手で終了する。リプレイにGPUは使わない。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
for s in 14000000 14000001 14000002 14000012 14000036; do
  ./scripts/run_jax.sh python scripts/replay_forager.py docs/results/sharing/confirm "/tmp/sharing-$s.gif" --sharing --seed "$s"
done
```

<a id="sharing-audit"></a>
### 査読後の再集計

[確認用の保存履歴](results/sharing/confirm/traces.npz)と[初期配置](results/sharing/confirm/inputs.npz)を使う。行は `pair_index` 順で組番号は0始まり、手数は1始まり。以下の数え方は[事後の記述](RESULTS.md#sharing-review)に限る。

1. 学習14手の一致は `train_D_action[:, :14]` と比較先の全14列が一致する行を取る。その行で `abs((snapshot_D[:,0]+snapshot_D[:,6])/2 - snapshot_H[:,0]) > 1e-6` を数える。接近以外の5係数の比較は各組の列1〜5で絶対差の最大を取る。評価側は全96列で行動が一致する組について `eval_*_p_eat` の最大絶対差を数える。演算はfloat64。10⁻⁶は事後集計用の線引きで、Sの回帰検査は完全一致のまま。
2. 足元に餌がある手は `train_S_seen_here`、隣にも餌がある手はこれと `train_S_seen_adj` の論理積。先頭14列に一度も積が真にならない93行では `train_D_weights[:, :14, :6]` とSの同じ列を全手照合する。
3. [スコアの発生元別寄与](THEORY.md#approach-sharing)は行動前の状態から求める。初手は初期状態、以後は前手の位置・身体・貯蔵・重みと既に食べた餌を除いた配置を用いる。[特徴量](../src/fluctlight/models/forager.py)とsoftmaxから餌への移動確率の和を計算し、保存された行動が隣の餌への移動なら1、それ以外なら0からこの和を引く。15手目の係数を0として、14手目から逆順に $z_t=1.5M_t+0.8z_{t+1}$ を計算する。$M_t$ は保存された `train_S_modulator`。スコアと $z_t$ の積を発生元別に合計し、初期値1.5を足した値を14手後の実測と照合する。
4. 07の成功2手は `C_action[:, :13]` が移動で `C_eaten[:, 1:14]` が正の組。先の手の更新後の身体を食事直前の身体とし、両手の `C_modulator` から変調の和を求める。同じ地図から複数組を数え得る。

**指標名の注意**　履歴の `*_probe` は身体3・貯蔵2での右移動確率。CSVの `probe_*_empty_approach` と `probe_*_occupied_eat` は身体6・貯蔵2。評価時の `trace_max` は両接近係数が同値なら共有、異なれば局面別の痕跡から求める。これらを同一定義の量として比較しない。

<a id="gain"></a>
## 実験11　初期反射と生涯更新

[計画](experiments/phase1-gain.md)は `92cca34`。開発は `0ba8eb3`、確認は開発結果を加えた `bb2b2f8`。再実行には該当版のクリーンなLinux環境を使う。台帳が更新されるので、別々の作業場所で実行する。確認はコミット済みの開発入力と集計からNを決める。両方とも実行前に計画を新規の実行フォルダーへ複製する。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
git status -sb && git log -1 --oneline
./scripts/run_jax.sh python scripts/exp11_gain.py --dry-run
./scripts/run_jax.sh python -m unittest discover -s tests
# 開発版で実行
./scripts/run_jax.sh python scripts/exp11_gain.py --stage pilot
# 確認版で実行
./scripts/run_jax.sh python scripts/exp11_gain.py --stage confirm
```

**検査履歴**　最初の検査で単独と2行一括の旧診断値 `probe`（身体3）の差が最大5.96×10⁻⁸。隣の地図の影響は形状を固定して隣だけを入れ替え、単独と1行一括も全項目で完全一致を要求した。行動、身体、摂取、重み等は単独と2行一括も照合した。次の検査で07の保存履歴に対し256行分割で `delta_max` の差が最大3.58×10⁻⁷。旧実装でも再現したため、07当時の1,024行一括に揃えた。最終74検査に合格した。形状を変えたときの浮動小数のビット一致は保証しない。実験11の実行単位は最大256行。独立NumPy照合は誤差上限5×10⁻⁵、行動・生死・位置・摂取・身体・貯蔵は完全一致。

<a id="gain-audit"></a>
### 事後検算　4倍の区間下限

保存された各地図の総摂取量差を餌の個数に直す。復元抽出1回分の度数分布を最小値から並べ、N回畳み込むと、N個の和の分布が得られる。各側の累積確率に初めて達する格子点を元の単位に戻す。事前の20,000回の線形補間区間も同じデータで照合する。新しい地図や行動は生成しない。

```bash
./scripts/run_jax.sh python - <<'PY'
import numpy as np
with np.load("docs/results/gain/confirm/traces.npz") as z:
    d = (z["L_4_eaten"] - z["F_4_eaten"]).sum(1, dtype=float)
n = len(d)
assert n == 1024 and (d % 3 == 0).all()
rng = np.random.default_rng(110917)
b = np.concatenate([d[rng.integers(0, n, (200, n))].mean(1) for _ in range(100)])
q = [.00625, .99375]
print((b <= 0).sum(), np.quantile(b, q, method="linear"))
x = (d / 3).astype(int)
offset = int(x.min())
h = np.bincount(x - offset) / n
p = np.array([1.])
for _ in range(n):
    p = np.convolve(p, h)
assert abs(p.sum() - 1) < 1e-10
cdf = p.cumsum()
print(cdf[-offset*n], (np.searchsorted(cdf, q) + n*offset) * 3/n)
PY
```

<a id="gain-replay"></a>
### 実験11のリプレイ

[確認入力](results/gain/confirm/inputs.npz)と[保存履歴](results/gain/confirm/traces.npz)を使用。地図番号は0始まり、シードは20,000,000＋番号。各倍率の先頭と、確認後に番号順で選んだ最初の勝例・敗例を示す。左が固定、右が生涯更新。両方死亡または96手で終了。初めて行動が分かれる手で一時停止する。勝敗の頻度には[全地図](results/gain/confirm/paired.csv)を使う。

| 初期倍率 | 選び方 | 地図番号とGIF | 固定F | 更新L | 初分岐 |
|---:|---|---:|---:|---:|---:|
| 0.25 | 先頭 | [0](figures/gain-0.25-20000000.gif) | 0 | 0 | なし |
| 0.25 | 最初の勝ち | [1](figures/gain-0.25-20000001.gif) | 0 | 6 | 10手 |
| 0.25 | 最初の負け | [22](figures/gain-0.25-20000022.gif) | 3 | 0 | 5手 |
| 1 | 先頭 | [0](figures/gain-1-20000000.gif) | 0 | 0 | 9手 |
| 1 | 最初の勝ち | [9](figures/gain-1-20000009.gif) | 0 | 15 | 6手 |
| 1 | 最初の負け | [2](figures/gain-1-20000002.gif) | 15 | 12 | 3手 |
| 2 | 先頭 | [0](figures/gain-2-20000000.gif) | 9 | 9 | 30手 |
| 2 | 最初の勝ち | [7](figures/gain-2-20000007.gif) | 30 | 33 | 15手 |
| 2 | 最初の負け | [10](figures/gain-2-20000010.gif) | 57 | 42 | 67手 |
| 4 | 先頭 | [0](figures/gain-4-20000000.gif) | 9 | 9 | 22手 |
| 4 | 最初の勝ち | [8](figures/gain-4-20000008.gif) | 39 | 42 | 57手 |
| 4 | 最初の負け | [1](figures/gain-4-20000001.gif) | 36 | 27 | 55手 |

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
./scripts/run_jax.sh python scripts/replay_forager.py docs/results/gain/confirm /tmp/gain.gif --gain 4 --seed 20000008 --dry-run
./scripts/run_jax.sh python scripts/replay_forager.py docs/results/gain/confirm /tmp/gain.gif --gain 4 --seed 20000008
```

<a id="season"></a>
## 実験13　生涯中の反転

[事前計画](experiments/phase1-season.md) · [結果](RESULTS.md#season) · [開発設定](results/season/pilot/prediction.md) · [確認設定](results/season/confirm/prediction.md)

WSL2ネイティブの清潔なcheckoutで、開発版は `b82c0fa`、確認版は開発の記録を収録した `2efff5e` を使用。下の開発と確認は各版で個別に行う。確認は収録済みの開発CSVから規模を再計算する。既存の台帳は保持し、再現実行と最初の確認を合算しない。

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
./scripts/run_jax.sh python scripts/exp13_season.py --dry-run
# b82c0fa
./scripts/run_jax.sh python scripts/exp13_season.py --stage pilot
# 2efff5e
./scripts/run_jax.sh python scripts/exp13_season.py --stage confirm
```

### 保存履歴からの検算

`inputs.npz` はseed・labels・noise。各 traces ファイルのA/Bは開始時の栄養側。形は組×96手、重みだけ末尾に10係数。CSVの *_first_reverse は初回逆転の手数、該当なしは0。以下は再実験を伴わない。主区間の計算は [nutrient_stats.py](../src/fluctlight/nutrient_stats.py) の compare に seed=130918 と実験13の列名を渡す。

```bash
./scripts/run_jax.sh python - <<'PY'
from pathlib import Path
import numpy as np
p = Path('docs/results/season/confirm')
rows = np.genfromtxt(p/'paired.csv', delimiter=',', names=True)
for world in ('flip', 'stable'):
    y = {k: np.zeros(len(rows)) for k in ('full', 'hold', 'common')}
    for x in 'AB':
        with np.load(p/f'traces_{world}_{x}.npz') as z:
            for key in y:
                post = z[key+'_eaten'][:,14:].sum(axis=1)
                np.testing.assert_array_equal(post, rows[f'{world}_{x}_{key}'])
                y[key] += post / 2
            d = z['full_weights'].astype(float) @ np.array([-1,0,0,0,-.4,-.2,1,0,.4,.2])
            if x == 'B':
                d = -d
            old = d[:,13] < 0
            crossed = old[:,None] & (d[:,14:] > 0) & z['full_alive'][:,14:]
            before = z['full_consumed'][:,14:].cumsum(1) == 0
            last = z['full_alive'].sum(1) - 1
            print(world,x,old.sum(),crossed.any(1).sum(),(crossed & before).any(1).sum(),
                  (old & (d[np.arange(len(rows)),last] > 0)).sum())
    for key in ('hold','common'):
        diff = y['full'] - y[key]
        np.testing.assert_array_equal(diff, rows[world+'_minus_'+key])
        print(world,key,diff.mean(),diff.std(ddof=1),(diff>0).sum(),(diff==0).sum(),(diff<0).sum())
PY
```

<a id="season-replay"></a>
### 実験13のリプレイ

[初期盤](results/season/confirm/inputs.npz)と[反転Aの履歴](results/season/confirm/traces_flip_A.npz)を使用。左は全更新、右は停止。画面の累積は生涯全体、CSVの主比較は15手目以降。先頭の[組0](figures/season-0.gif)は最初の勝ちでもあり、[組14](figures/season-14.gif)は最初の負け。A開始方向だけの例。14手終了と15手終了で一時停止し、最初の行動分岐を表示する。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
d=docs/results/season/confirm
./scripts/run_jax.sh python scripts/replay_season.py "$d" /tmp/season.gif --index 0 --dry-run
for i in 0 14; do
  ./scripts/run_jax.sh python scripts/replay_season.py "$d" "/tmp/season-$i.gif" --index "$i"
  cmp "/tmp/season-$i.gif" "docs/figures/season-$i.gif"
done
```

<a id="nutrient"></a>
## 実験12　2種餌の栄養対応を別地図で試す

[事前計画](experiments/phase1-nutrient.md)は `3cbb96e`。次のコミットで11の処理速度の換算を毎秒69,431手に訂正した。仮説・シード・判定式は同じ。Linuxホーム配下のクリーンな実行版で行う。開発は `ec1316e`、確認の再開は中断時の保存履歴を含む `560b270`。台帳が変わるため各版の作業場所を分ける。確認版は保存済みの開発入力と対応差CSVが必要。判定設定は実行前に `runs/<exp_id>/prediction.md` に記録する。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
git status -sb && git log -1 --oneline
./scripts/run_jax.sh python scripts/exp12_nutrient.py --dry-run
./scripts/run_jax.sh python -m unittest discover -s tests
# 開発版で実行
./scripts/run_jax.sh python scripts/exp12_nutrient.py --stage pilot
# 保存済みの入力とF・Sで同じ確認を再現
./scripts/run_jax.sh python scripts/exp12_nutrient.py --resume
```

[条件と実行](../scripts/exp12_nutrient.py) · [行動と更新](../src/fluctlight/models/nutrient.py) · [独立参照](../src/fluctlight/nutrient_reference.py) · [統計](../src/fluctlight/nutrient_stats.py)

`inputs.npz` には `train_` と `eval_` それぞれのseed、labels（0空、1=A、2=B）、noiseを保存する。`traces_D.npz` 等の `train_A_weights[:,13]` はAに栄養があった訓練の14手直後。`eval_AB_eaten` はその重みをBに栄養がある評価へ渡した経路の各手の栄養摂取量。`consumed` は消えたラベル、`here` は行動前の足元。評価の重みは一定で、基準値・痕跡は初期化して診断用に追跡する。各組、各条件で2訓練・4評価を実行する。

最初の確認（`62e369f`、`--stage confirm`）は主比較算出前に初手確率の照合で中断した。[再開記録](experiments/phase1-nutrient-resume.md)のとおり、`--resume` は同じ入力のF・Sを保存履歴から再検査し、Dの訓練から続ける。全型を再計算するオプション `--stage confirm` は現行版で全型のバッチ境界が変わるので、浮動小数のビット一致は保証しない。

### 保存履歴から2つの主比較を検算する

```bash
./scripts/run_jax.sh python - <<'PY'
from pathlib import Path
import numpy as np

p = Path("docs/results/nutrient/confirm")
c = {}
for arm in "FSD":
    with np.load(p / f"traces_{arm}.npz") as z:
        aa, ab, ba, bb = [z[f"eval_{k}_eaten"].sum(1, dtype=float)
                          for k in ("AA", "AB", "BA", "BB")]
    c[arm] = (aa - ba + bb - ab) / 2
assert (c["F"] == 0).all()
x = np.column_stack([c["D"], c["D"] - c["S"]])
n = len(x)
rng = np.random.default_rng(120917)
b = np.vstack([x[rng.integers(0, n, (125, n))].mean(1) for _ in range(160)])
print(x.mean(0), x.std(0, ddof=1), np.median(x, 0))
print((x>0).sum(0), (x==0).sum(0), (x<0).sum(0))
print(np.quantile(b, [.0125, .9875], axis=0, method="linear"))
for v in x.T:
    k = (v / 1.5).astype(int)
    assert (k*1.5 == v).all()
    offset = k.min()
    h = np.bincount(k-offset) / n
    p = np.array([1.])
    for _ in range(n):
        p = np.convolve(p, h)
    print((np.searchsorted(p.cumsum(), [.0125, .9875]) + n*offset) * 1.5/n)
PY
```

各区間は両側97.5%。畳み込みはこの標本からの復元抽出分布を計算し、有限回の乱数の影響を確認する。母平均の確率ではない。

<a id="nutrient-replay"></a>
### 実験12のリプレイ

[確認用の保存履歴](results/nutrient/confirm/traces_D.npz)から、種類別Dの評価世界がAの2列を表示する。左は訓練A、右は訓練B。黄色の丸Aは栄養3、紫の四角Bは栄養0。初めて行動が異なる手で一時停止し、双方の死亡または96手で終わる。先頭と、確認後に組番号順に選んだAAの対BA勝例・敗例を示す。事前判定にはB世界を含む全4列を使う。

- [組0](figures/nutrient-0.gif) は先頭で最初の勝例。3手目に分岐、AAは33、BAは3。両評価世界を合わせた一致利益は+27。
- [組7](figures/nutrient-7.gif) は最初の敗例。21手目に分岐、AAは24、BAは27。両評価世界を合わせた一致利益は−1.5。

```bash
export LAB_JP_FONT=/mnt/c/Windows/Fonts/YuGothB.ttc
./scripts/run_jax.sh python scripts/replay_nutrient.py docs/results/nutrient/confirm /tmp/transfer.gif --index 0 --dry-run
./scripts/run_jax.sh python scripts/replay_nutrient.py docs/results/nutrient/confirm /tmp/transfer.gif --index 0
```
