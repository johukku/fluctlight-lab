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

### Stage 0-1：`pymdp` v1.0.5（JAX）T字迷路の能動的推論
- **条件**：10シード × 40トライアル、Trial 21 で報酬位置を反転（厳密 FP32、ピーク VRAM `256.01 MB`、合計 `77.94 s`）
- **結果**：
  - 初期（Trials 1–5）の手がかり探索率：標準条件 `40.0%`（Trial 1 は `100.0%`）／外部報酬ゼロ条件 `94.0%`
  - Trial 21 反転直後の VFE スパイク：`0.1239 → 2.2002 nats`（約 17.8倍）
  - 信念回復：**2試行**、報酬獲得率回復：**3試行**

![Stage 0-1 T-Maze Diagnostics](docs/figures/exp01_tmaze_diagnostics.png)

### Stage 0-2：Flow-Lenia（JAX）質量保存 vs 通常 Lenia（30% 局所欠損テスト）
- **条件**：`128×128×2` 周期グリッド、Step 200 で個体領域の 30% を強制ゼロ欠損（厳密 FP32、ピーク VRAM `96.44 MB`、合計 `5.98 s`）
- **結果**：
  - **Flow-Lenia（質量保存あり）**：総質量保存相対誤差 `7.986e-06`（欠損後も `1.182e-05`）。欠損後も局在構造を再閉合・再安定化して自律移動を維持（空間エントロピー `6.0873 → 5.7312 nats`）
  - **Standard Lenia（質量保存なし）**：総質量が 29.9 倍へ膨張し、個体境界が崩壊（空間エントロピー `8.7230 → 8.6862 nats`）

![Stage 0-2 Flow-Lenia Snapshots](docs/figures/exp02_flow_lenia_snapshots.png)

![Stage 0-2 Flow-Lenia Timeseries](docs/figures/exp02_flow_lenia_timeseries.png)

![Stage 0-2 Flow-Lenia Animation](docs/figures/exp02_flow_lenia_animation.gif)
