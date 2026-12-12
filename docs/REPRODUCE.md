[Fluctlight Lab](../README.md) / [予備実験の結果](RESULTS.md)

# 予備実験を再現する

今すぐ動かせるのは **T字迷路** と **Flow-Lenia** です。どちらも JAX と GPU を使います。新 Phase 0 の [検査仕様](PHASE_0.md) は実装前です。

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

[ラッパー](../scripts/run_jax.sh) が `src/` を Python の検索先に追加し、JAX 読み込み前に `XLA_PYTHON_CLIENT_PREALLOCATE=false` を設定します。依存関係は [JAX 用の定義](../envs/jax/pyproject.toml) と [固定したバージョン](../envs/jax/uv.lock) を参照してください。

## 2　短い動作確認

```bash
./scripts/run_jax.sh python scripts/check_env.py --backend jax
./scripts/run_jax.sh python scripts/exp01_pymdp_tmaze.py --dry-run
./scripts/run_jax.sh python scripts/exp02_flow_lenia.py --dry-run
```

- [環境検査](../scripts/check_env.py) は研究機の機種名まで照合します。別の GPU では機種名の検査で停止する場合があります。実験スクリプト自体も GPU を要求します。
- T字迷路では A の学習と D の持ち越しを切った経路も検査します。Flow-Lenia では6ステップ分の状態の有限性などを調べます。
- `[DRY-RUN PASS]` は短い検査の通過を示します。両実験の短い検査では実験結果や台帳の行を生成しません。

## 3　保存済みの条件で本実行する

以下は別々に実行できます。結果は新しい実行IDで保存され、台帳に行が増えます。過去の実行IDを再利用しないでください。

```bash
./scripts/run_jax.sh python scripts/exp01_pymdp_tmaze.py \
  --num-seeds 10 --num-trials 40 --reversal-trial 21

./scripts/run_jax.sh python scripts/exp02_flow_lenia.py \
  --grid-size 128 --maint-steps 200 --recover-steps 300 \
  --seeds 42,0,1,2,3,4,5,6,7,8 --init-noise 0.05
```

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
- `summary.json`、試行別または時刻別の CSV、`figures/` を一緒に見ます。台帳のローカル出力パスに対応する公開図は [結果ページ](RESULTS.md) にあります。
- 新しい研究仮説を試す場合は、[共同研究の手順](../AGENTS.md) に沿って実行前に予測と棄却条件を記録します。失敗や中断も記録し、既存の台帳行を消しません。

PyTorch の比較実験を行う場合だけ、別の `envs/torch` と [専用ラッパー](../scripts/run_torch.sh) を使います。ここに挙げた2件の再現に PyTorch は不要です。
