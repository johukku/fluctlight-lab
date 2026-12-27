# Fluctlight Lab　次のセッションへ

**2026年12月27日（日本時間）｜Phase 1｜実験25〜25Hと26は確認・自己検算・外部査読受領済み。消去課題を区切り、5.1に復帰。08の保存値を再集計し、27を提案。27は未承認。**

### 現在の担当と境界

研究責任者の指示で、Astra（Codex）が実験と監督を兼任する。計画、反例、実装、実行、物理と情報の境界の検査、集計、文書、図とリプレイ、PR、統合まで担当する。自分の点検は別実装を使っても自己検算。外部査読は研究責任者を介してCarbonが担当する。実験25と26の査読は受領済み。研究の方向、理論の正式採否、本実験とPhase移行の承認、P8と4.10は研究責任者に残る。Codexのサブエージェントは使わない。

### 再開位置

- Claudeの実験記録の基準版は `74675ae74423710392c527a5340893fd3e4c84fb`（`claude/phase1-forgetting`）。Astraが `codex/finish-phase1-forgetting` で引き継いだ。[共同研究の手順](AGENTS.md)に従い、両環境、GitHubのmain、PR、台帳を照合する。統合後はこの文書を含む最新mainを使い、基準版に戻さない。
- [実験24の訂正](docs/RESULTS.md#knowing-correction)を反映した。実験25の[原案](docs/experiments/phase1-forgetting.md)、[採用仕様・変更・判定・検算](docs/experiments/phase1-forgetting-execution.md)、[結果](docs/RESULTS.md#forgetting)、[保存値](docs/results/forgetting/)、[再現](docs/REPRODUCE.md#forgetting)を参照。全8部分の確認は各一度で終了。再集計と履歴復元に限り、再確認として同じ種を流さない。過去のClaudeへの実施依頼を再発行しない。
- 各8,192組。43項目のうちB1、B6、F1は逆方向で不支持。D7だけ反転のない25組を除く。Astraは保存値、保存した行動、16/352区画の復元、別実装の先頭4組、開発時の丸めを点検。長い経路全体が倍精度と一致したわけではない。確認後は判定とモデルを変更していない。
- [判断](docs/ROADMAP.md#phase1-status)　次の練習で損失を伝えるDは、自由選択の192枠で巡数を減らしたが、誤差は増えた。長い条件では向きが変わり、規則反転と見本だけの例外でも優劣が変わる。Dも即時に伝えるIも4.2の本線への正式採用は保留。
- **査読後の現在地**　[PR #32](https://github.com/johukku/fluctlight-lab/pull/32) の統合版 `305328b8274f21bba94ab146b767ec9cec211a23` を基準に、Astraが25B・25Dの保存行動と各部の保存値を事後に自己検算。43項目の判定は維持。25Hの初練習でDの点が練習の重みを押す向きは25Dと逆。25Bの終端の白紙だけでは外れの差を説明できない。25Eの偽操作では、本人の予測と同じ日程で消した場合の予測を分ける。25E・25G・25Hの全経路を再生成していない。研究責任者の手元に返答書と再集計一式（`Fluctlight-Exp25-Astra-on-Carbon.zip`）。査読原文と個人宛の返答は公開資料に含めない。
- **最新の確認**　2026年12月26日、研究責任者が[実験26](docs/experiments/phase1-settlement.md)を承認。Astraが `codex/phase1-settlement`（[PR #33](https://github.com/johukku/fluctlight-lab/pull/33)）で実施。計画版 `76ec1ba9f40ed65ef0fef47e24efcdda82389478`、確認実行版 `b8194acbc94029cc509e84779b69de4b8702daa5`。[受領](docs/results/settlement/confirm/receipt.json)を確認してから `exp26_confirm_20261226_231203` で302,000,000から8,192組を一度だけ使用した。統合後の基準はPR #33を含む最新main。実行版に巻き戻したり同じ確認を再実行したりしない。
- **結果**　[4項目とも支持](docs/RESULTS.md#settlement)。25DのLで精算分だけを練習対休みの選択から外したL′は、練習が増え、白紙時間と一生の外れが減った。消しては覚え直す巡数と消費は増えた。直後の消去確率をそろえても以後の履歴は変わる。査読前はL′の本線採用を保留した。本人の意図は未判定。全6条件の保存行動で自己検算し、先頭32組では選択から別実装で再現。[再現手順・選例](docs/REPRODUCE.md#settlement)と[保存値](docs/results/settlement/)を参照。
- **26の査読後**　[PR #33の統合版](https://github.com/johukku/fluctlight-lab/commit/e7194fdf47b1c69b9559cf47ec12d3152b498d88)を基準に `codex/exp26-review-notes` で[査読後の点検](docs/experiments/phase1-settlement-review.md)を記録。切り詰めの順序を修正した（`2e8fe56`）。確認では発火せず、判定を維持。保存行動と精算から再集計し、再消去回数と機会あたりの割合を区別した。Astraの案は現行L′を4.2の自己破壊対策に不採用、診断用に保持。研究責任者宛の返答と再集計一式は `Fluctlight-Exp26-Astra-on-Carbon.zip`。査読原文・私信は公開資料に含めない。統合後はこの変更を含む最新mainを使う。
- **5.1へ復帰**　基準は[PR #34](https://github.com/johukku/fluctlight-lab/pull/34)の統合版 `5003847c6b12d11a9de6cf6004b6e6b2217d3798`。研究責任者の指示でGemini Neonも活用。Astraが `codex/phase1-return-audit` で[08の再集計](docs/RESULTS.md#returns)と[理論32](docs/THEORY.md#return-score)を記録した。保存行動・更新行列を固定し、GeminiのNumPy計算でも冒頭14手を自己検算した。[再現手順](docs/REPRODUCE.md#return-audit)。確認集合の再実行はしていない。統合後は本記録を含む最新mainを使う。
- **27は準備のみ**　研究責任者の指示により、[実験27案](docs/experiments/phase1-return.md)は実行未承認。Windowsの `codex/prepare-exp27`（基準 `5f1fa84a1bb27e7833da6ecccd3f3a22f2191813`）に作業を分離した。WSLとGitHubのmainは基準版のまま。実験08の既存経路に、27専用の呼び出しで有効になる[4条件](src/fluctlight/models/forager.py)と[上達の点](src/fluctlight/models/return_score.py)を準備。[集計・照合](src/fluctlight/return_stats.py)、[6件のテスト](tests/test_return_score.py)、[2手の動作確認用の入口](scripts/exp27.py)を作成。Gemini Neonは計算順序・分母・14手境界の設計を点検した。構文と静的検査まで。テストも動作確認も実行せず、実験データを生成していない。
- **承認後の作業**　計画を確定してGitHub受領を記録し、WSLネイティブで旧08との一致、上のテストと動作確認を検査する。開発・確認の実行入口、シード重複検査、台帳、保存と再現、外部4問と時期別の集計、図・リプレイはまだ用意していない。開発後に確認数を確定し、確認実行版の受領を別に記録する。消去課題は再開しない。5.1の低・高残量比較、自己変更、直接結合、Phase移行は未承認。4.10とP8は研究責任者に残る。

---

## 旧記録　2026年12月25日（当時の依頼と判断）

以下は担当変更と確認実行より前の記録。現行の指示は上を優先する。

**2026年12月25日（日本時間）｜Phase 1｜実験24まで統合済み。実験25は承認済み、依頼資料を作成済み。**

実験記録の基準は [PR #30](https://github.com/johukku/fluctlight-lab/pull/30) の統合版 `0382b18498c90f29522b5095b011f63fb3e84e1b`。その後の引き継ぎ整備では実験を開始していない。次のセッションでは現在のHEADを使い、基準版に巻き戻さない。

## 最初に確認すること

[共同研究の手順](AGENTS.md) に従い、Windowsの編集用チェックアウトとWSL2 Ubuntu-24.04の `~/research/fluctlight-lab` の両方で作業状況を確認する。GitHubのmain・作業ブランチ・PR、実行中の処理、`runs/registry.csv` とローカルの実行記録がこのメモより新しければ、進んだところから再開する。確認用の種は実行履歴を確かめるまで開かない。

- **Astra（Codex）**　設計と独立点検の担当。実験25の依頼資料は作成済み。Claudeが進めていれば同じ実験を起動しない。研究責任者から届く報告をコード、保存値、事前計画と照合し、変更の妥当性、反例、提言の採否と次の一手を返す。
- **Claude**　研究責任者から実施依頼を受けたら、下記の依頼書、査読書、原案を読み、実験24の査読反映と実験25を担当する。独自の変更・拡張とAstraへの提言は許可済み。得失と既に見た情報を説明する。計画と各確認実行版のGitHub受領を実行前に記録する。検査、いつものGIFと比較図のREADME・PR掲載、マージコミットでの統合、両環境の同期、報告まで進める。
- **研究責任者**　両者の間で依頼と提言を取り次ぎ、最終判断を持つ。次にCarbonへ相談する候補は、24Dで回数表が勝った理由を、採点の揺れと訓練そのものの揺れに分けられるか。依頼時期は未定。

### 依頼資料

研究責任者のWindowsのダウンロードフォルダ（通常は `$HOME\Downloads`）に次のファイルがある。私的な依頼書を公開リポジトリに転載しない。

| ファイル | 内容 |
|---|---|
| `Fluctlight-Exp25-Claude.md` | 今回の実施範囲、変更権限、確認実行・統合・報告の手順 |
| `Fluctlight-Exp24-Astra-Review.md` | 査読と再計算例。査読時点の未承認という記述は今回の承認より前 |
| `Fluctlight-Exp25-Astra.md` | 公開用原案。採用版と変更の説明は別に残す |
| `Fluctlight-Exp25-Claude-Package.zip` | 上の3ファイルをまとめたもの |

## 直近の判断

研究の原点は、自分を変えられる存在が結果を見通しても思いやりや好奇心を残すか。良いものを保つ力と誤りを直す力を分けたい。[研究方針の柱C](RESEARCH_DIRECTIVE.md#curiosity-choice) と4.2、4.5、5.5を読む。

**実験24の点検済みの範囲**　[計画](docs/experiments/phase1-knowing.md)、[変更と実行記録](docs/experiments/phase1-knowing-execution.md)、[結果](docs/RESULTS.md#knowing)、[理論第30節](docs/THEORY.md)、[保存値](docs/results/knowing/)を参照。Astraは保存記録の41判定（支持36、不支持5）と見本交換3件を再集計し、主要部分を別計算で点検した。全経路の再実行や全テストの追試はしていない。再集計はWSLのリポジトリ直下で `./scripts/run_jax.sh python scripts/check_knowing.py` を使う。

- 24Bでは同じ回数の予習でも内容が後の選択に効いた。24Cで薄れたのは行動の癖。今回消すのは予測の記憶。
- 査読反映は未完。習得の時点と判定窓、再訪と順位逆転、H8の本人に合わせた日程の効果、24Dの比較相手、24Eの外からの変化と自己消去の違いを点検する。過去の事前判定は保存する。

**実験25の原案［要検証］**　研究者が用意する一つの予測値の消去操作を使い、24の採点、前回の採点との収支、同じ見本で消去前から訓練後まで比較する方式を調べる。三つ目の方式の正式採用は保留中。

1. 25では、消去直後に必ず練習すると消す癖が育つか。
2. 中心の25Bでは、消去・練習・休みを自由に選べるとき、消去→再獲得→再消去が増えるか。減点が練習を弱め、忘れたまま放置する危険も測る。
3. 25Cでは、正しい知識を保ちつつ、実際に規則が変わったときは古い誤りを手放せるか。見本だけが外れた場合も調べる。

Phase 1の設計型診断（`god_experiment: true`）。本人の価値・β・学習則の変更、他者との直接結合、研究方針4.2の本線変更、Phase移行、P8の代行、4.10の執筆、実験26は今回の範囲外。次の担当者は進行状況が変わった時点でこのファイルを更新する。
