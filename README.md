# Fluctlight Lab — 非LLM・ボトムアップ自律知能＆人工生命 研究ラボ

**「外部からのテキスト模倣（LLM）や人為的報酬に頼らず、内部の恒常性（ホメオスタシス）・局所可塑性・物理法則から自律知能と生命性を立ち上げる」** ための研究実験リポジトリです（WSL2 Ubuntu 24.04 ネイティブ環境）。

> デスクトップ常駐アプリ（趣味側）のリポジトリ [`johukku/project-fluctlight`](https://github.com/johukku/project-fluctlight) とはコード・環境・実験ログを完全に分離しています。

---

## 研究ロードマップ（主軸：ルートB × 将来ルートA合流）

- **Stage 0（完了）**：知能側（能動的推論）と生命側（連続人工生命）の原体験・基準再現
- **Stage 1（次期）**：ルートB「死なないために学び、世界を知る個体」——恒常性×局所可塑性（三因子則・能動的推論）の 2D 最小生態系（Mini-Biosphere）
- **Stage 2〜3**：多シード統計・ノックアウト／30%損傷自己修復・ALife 創発・共進化への統合

---

## 環境構成と実行ルール（RTX 3060 Ti 8GB / 厳密 FP32）

PyTorch と JAX は `uv` で完全分離しています。実行は必ずラッパースクリプト経由で行います。

```bash
# 環境検証
./scripts/run_jax.sh python scripts/check_env.py --backend jax
./scripts/run_torch.sh python scripts/check_env.py --backend torch

# Stage 0-1 / Stage 0-2 の再現
./scripts/run_jax.sh python scripts/exp01_pymdp_tmaze.py --dry-run
./scripts/run_jax.sh python scripts/exp01_pymdp_tmaze.py
./scripts/run_jax.sh python scripts/exp02_flow_lenia.py --dry-run
./scripts/run_jax.sh python scripts/exp02_flow_lenia.py
```

- `scripts/run_jax.sh` は `XLA_PYTHON_CLIENT_PREALLOCATE=false` を強制し、8GB VRAM の事前占有を防ぎます。
- 深層予測符号化・自由エネルギー計算・連続時間積分は `float32`（TF32 明示無効化：`highest` / `fp32_precision="ieee"`）を厳守します。
- 全実験結果の台帳は [`runs/registry.csv`](runs/registry.csv) に記録しています。

---

## Stage 0 実測サマリ（確認済み）

> 2026-12-11 に再検証した結果です（`stage0/rigor-fixes` ブランチ）。初回（2026-12-10）の解釈のうち、裏付けが弱かった「自己修復」「自律移動」「回復は A の学習による」は下のとおり改めました。初回の記録は `runs/registry.csv` にそのまま残しています。

### Stage 0-1：`pymdp` v1.0.5（JAX）T字迷路の能動的推論
- **条件**：10シード × 40トライアル、Trial 21 で報酬位置を反転（厳密 FP32、ピーク VRAM `256.01 MB`、合計 `181.17 s`、commit `d21896b`、run `exp01_tmaze_20261211_224449`）
- **結果（標準条件）**：
  - 初期（Trials 1–5）の手がかり探索率：標準条件 `40.0%`（Trial 1 は `100.0%`）／外部報酬ゼロ条件 `94.0%`
  - Trial 21 反転直後の VFE スパイク：`0.1239 → 2.2002 nats`（+2.08）
  - 回復：試行末の信念は **2試行**、報酬獲得率は **3試行**、試行開始時の事前信念（D）は **6試行** で 0.80 を超える
  - 試行末の信念は報酬／罰の観測でその場で決まるため、「信念の回復」より事前信念 D の回復のほうが学習の指標として適切

#### 回復経路の切り分け（アブレーション、標準 C・10シード）

| 条件 | 反転前5試行の手がかり探索 | 反転後5試行の報酬率 | 報酬の回復 | VFE スパイク | A の文脈依存度（最終） |
|---|---|---|---|---|---|
| Full（A 学習 + D 持ち越し） | 0.00 | 0.60 | 3試行 | +2.08 | 0.673 |
| A 学習なし（D 持ち越しのみ） | 0.00 | 0.60 | 3試行 | +1.29 | 0.600（固定） |
| D 持ち越しなし（A 学習のみ） | 0.98 | 1.00 | 1試行 | +0.00 | 0.655 |
| どちらもなし | 0.98 | 1.00 | 1試行 | +0.00 | 0.600（固定） |

- **「手がかりを見なくなる癖」と「反転のコスト」を生むのは、試行をまたいで持ち越す文脈の事前信念 D**。D が確信に達すると手がかりの情報利得が消え、手がかりを見ずに腕へ直行する。
- 当初の仮説「A が文脈に依存しなくなり（"この腕が当たり"）、手がかりが要らなくなる」は **否定**。A の文脈依存度は初期値 0.6 から下がらず、むしろ 0.67 へ強まる。A の学習の有無で報酬の回復は変わらない（どちらも 3 試行）。
- 回復の流れ：反転で罰を受ける → D が崩れる → 不確かになった分、手がかりの情報利得が戻り、再び手がかりを見に行く（Trial 23–25）→ 報酬が戻る。
- この課題では手がかりにコストが無いので、D を持ち越すほうが損をする（全試行の報酬率：Full `0.9475` ／ D 持ち越しなし `0.99`）。「慣れ」が得になるのは確かめにコストがかかる場合で、それは Stage 1 で手がかりに時間・エネルギーのコストを付けて調べる。[要検証]

![Stage 0-1 T-Maze Diagnostics](docs/figures/exp01_tmaze_diagnostics.png)

![Stage 0-1 T-Maze Ablation](docs/figures/exp01_tmaze_ablation.png)

### Stage 0-2：Flow-Lenia（JAX）質量保存 vs 通常 Lenia（30% 欠損テスト）
- **条件**：`128×128×2` 周期グリッド、Step 200 で質量の 30% をゼロにする、**10シード**（初期ノイズ U[0.95, 1.05] のみがシードで変わる）（厳密 FP32、ピーク VRAM `96.57 MB`、合計 `46.38 s`、commit `5324e14`、run `exp02_flow_lenia_20261211_224008`）
- **Flow-Lenia（質量保存あり）**：
  - 質量の相対誤差：欠損前の最大 `8.0e-06`、欠損後の最大 `1.2e-05`（全シード）。ただし誤差はステップごとに単調に増えており、FP32 の積み上げによる系統的なずれと見られる [要検証]
  - **個体性**：10/10 シードで、終了時に連結成分 1 個が質量の `99.2%` を持つ（欠損前も `99.2%`）。欠損後も 1 個体のまま保たれる
  - **形の回復（自己修復）はしていない**：欠損前の形との類似度は欠損直後 `0.838` → 終了時 `0.678`。10/10 シードで直後より下がる。元の形に戻るのではなく、**小さく丸い別の形で再安定化**する
  - **移動**：欠損前（Step 50–199）の重心の正味移動 `3.44 ± 0.46 px`（直進度 `0.92`）。遅いがほぼ一方向に流れる。欠損後（Step 250–499）は `4.65 ± 3.88 px`（直進度 `0.58`）で、シードによって 0.5〜11.5 px とばらつく。速度 0.02 px/step 程度で、はっきりした「自律移動」とまでは言えない
- **Standard Lenia（質量保存なし）**：総質量が `29.9` 倍に膨らみ、欠損前の時点で `74` 個の成分に分かれて格子を埋める（最大成分の質量は `18.7%`）
  - 注意：このパラメータでは Standard Lenia は個体を作らないので、欠損は「格子の帯を消す」操作になる。同じ成長則でも質量保存が無いと境界を保てないことの例示で、個体どうしの比較ではない

![Stage 0-2 Flow-Lenia Multi-Seed](docs/figures/exp02_flow_lenia_multiseed.png)

![Stage 0-2 Flow-Lenia Snapshots](docs/figures/exp02_flow_lenia_snapshots.png)

![Stage 0-2 Flow-Lenia Timeseries](docs/figures/exp02_flow_lenia_timeseries.png)

![Stage 0-2 Flow-Lenia Animation](docs/figures/exp02_flow_lenia_animation.gif)

### Stage 1 へ持ち越す課題
- 手がかり（確かめ）にコストを付け、D の持ち越し（慣れ）が得になる条件と損になる条件を作る
- Flow-Lenia で、元の形に戻る「修復」が起きるパラメータを探す（今は再安定化まで）
- 個体を作る Standard Lenia の対照（同じ大きさの個体どうしの比較）
