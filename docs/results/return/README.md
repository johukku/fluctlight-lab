# 実験27の記録

[事前計画](../../experiments/phase1-return.md) · [確認数を決めた経緯](../../experiments/phase1-return-execution.md) · [結果](../../RESULTS.md#exp27) · [保存行動の再集計と図の再生](../../REPRODUCE.md#exp27)

計画のリンクを開くときは上の事前計画を使う。下の原本の写しは、計画本文と各実行前の設定をバイト単位で保持している。本文中の相対リンクは計画の置き場所を基準にしているため、公開用の写しはテキストとして置いた。実行時の名前は `runs/<exp_id>/prediction.md`。

| 用途 | 実行前の原本の写し | 各世界の値 | 実行記録 |
|---|---|---|---|
| 動作確認8世界 | [計画と設定](smoke/prediction.md.txt) | [集計](smoke/units.npz) | [概要](smoke/summary.json) |
| 開発512世界 | [計画と設定](dev/prediction.md.txt) | [集計](dev/units.npz) | [概要](dev/summary.json) |
| 確認4,096世界 | [計画と設定](confirm/prediction.md.txt) | [集計](confirm/units.npz) | [概要](confirm/summary.json)・[GitHub受領](confirm/receipt.json) |

[確認の各手の記録](confirm/records/)には、同じ世界の4条件を点なし、全体、餌と壁、身体と貯蔵の順で保存した。点なしでも予測器は更新する。[再集計](audit.json)と[図・リプレイ](figures/)はこの記録を使った。
