# AMD Max Ops

カメラBEVの自動設計・別GPUサーバーでの学習・AMD Ryzen AI Max NPUでの評価を繰り返す、研究用実験基盤。**実機接続前の統合プロトタイプ**であり、車両制御用途・Euro NCAP適合判定には使用できません。

[PandaSetの全背景予測の切り分けと再現手順](docs/occupancy/README.md)（2026-12-24）。学習ワーカーの `--bev-bn` で修正を有効にできます。実データの合格基準は未達です。

## 構成

- **Qwen API / Claude Code**: 構造パラメータをJSONで提案（ツール実行なし）。
- **GPU学習サーバー**: 共有POSIXファイルシステムのキューを監視。PyTorchで固定された学習コードを実行し、ONNX opset 17を出力。
- **Ryzen AI Max**: BF16/INT8探索、Vitis AI EP実機ベンチ、同一候補のCPU FP32との比較、GTとの比較。
- **最適化制御**: 3 TOPS目標の推定演算量、精度ゲート、P95レイテンシで順位付け。
- **監視**: ローカルHTTPダッシュボード、JSON・CSV・ログ。

構造探索は固定LUTのカメラ→BEV投影＋CNN＋占有・距離ヘッドの専用モデル。任意の自社BEVネットワーク・公開モデルは既存のONNX最適化基盤に接続できますが、自動再学習にはモデル/データアダプタの拡張が必要です。

## ステップ 0 — NPU SDKの導入

Ryzen側は Ubuntu 24.04、対応するRyzen AI SDK/ドライバ/AMD Quarkを公式手順でインストールしてください。
https://ryzenai.docs.amd.com/en/latest/linux.html

```bash
source /opt/xilinx/xrt/setup.sh
source /path/to/ryzen-ai-venv/bin/activate
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:${RYZEN_AI_INSTALLATION_PATH}/onnxruntime/lib/:${LD_LIBRARY_PATH:-}"
python lab.py check
python -m unittest discover -s tests -v
```

AMD専用ORTを通常のpip版で置換しないでください。AMD quicktest成功後、単体テスト：
```bash
python examples/make_demo.py
python lab.py run configs/demo.json
```

## ステップ 1 — Qwen

既に動作しているClaude Codeゲートウェイを利用します。Anthropic Messages互換APIが必要です。
```bash
cp qwen.env.example qwen.env
chmod 600 qwen.env
# 実際のURL・モデルID・認証方法に編集
source qwen.env
claude --bare -p --tools "" --disallowedTools "mcp__*" --model "$ANTHROPIC_MODEL" "Reply OK"
```

Qwenに送信するデータは構造仕様、集約指標と実験状態のみです。画像・GT・重み・APIキーをプロンプトに含めません。CLI/プロキシの実通信・記録は管理者が確認し、組織で許可されたAPIを使ってください。Qwenの出力は許可された探索範囲に限定し、ネットワークコードを直接実行せず、信頼済みモデルビルダーに渡します。自動生成Pythonの別機能 `lab.py --agent --execute-agent-code` については [従来のONNX最適化手順](docs/onnx-lab.md) を参照。

## ステップ 2 — GPUサーバー

GPU側に同じリポジトリを用意し、対象GPU向け公式PyTorch、NumPy、ONNXを導入します。NPU側とGPU側が読み書き可能な専用の共有キュー（NFS等）と、同じ内容のデータセットを用意します。実際の共有パスに configs/pipeline.json の queue/dataset を合わせます。共有ディレクトリの書き込み権限は信頼できる実験アカウントに限定してください。単一または複数ワーカーで原子的なrenameによるclaimを使用します（POSIXファイルシステム必須、S3直接モック不可）。

```bash
python -m maxops.queue --queue /shared/queue --dataset /shared/scene_dataset --epochs 20 --batch 4 --device cuda
```

実験ごとに新規学習し、validation loss最良の重みを静的バッチ1でエクスポート。ワーカー異常終了時は running のままとなり、コントローラはタイムアウトで止まり、重複実行しません。GPUホストへのSSH接続・クラウドリソース作成・データ転送は自動で行いません。

## ステップ 3 — データとLiDARラベル

```text
scene_dataset/
  lut.npy                  # [K, Hbev, Wbev, 3] integer (camera,y,x)
  train/*.npz
  validation/*.npz
  calibration/*.npz
  eval/*.npz               # 探索用の評価（チューニング）
  holdout/*.npz            # 最終凍結モデル用（探索不使用）
```

NPZ: image float32 [1,Ncam,3,H,W]（学習では先頭batch軸なしでも可）、gt__mask [Hbev,Wbev]（0=観測されたground、1=obstacle、255=unknown、他クラスは実ラベル）、gt__distance [Hbev,Wbev]（水平距離m、未知NaN）、gt__scenario 文字列配列。対象ONNX入力は常に image です。同期済みカメラとLiDAR、較正・TFを準備してください。LUTは外部で地面等の仮定に基づいて生成した固定対応。camera=-1 は無効。時変カメラ姿勢や動的深度投影は未実装。

```bash
python -m maxops.lidar --input synchronized_frame.npz --output eval/0001.npz --bounds 0 80 -20 20 --shape 200 100 --scenario CCRs --scenario night
```

入力ファイルの keys: image, points（LiDAR座標 [N,>=3]）, lidar_to_ego（4x4剛体変換）。地面/障害物の高さはコード既定の簡易しきい値、観測のないセルは未知。障害物距離はセル内最短の水平距離。LiDARの遮蔽、路面傾斜、密度、較正・時刻同期誤差の影響があり、クラス識別や自由空間の正式教師データの代替ではありません。シーン単位でsplit（同一画像の重複は検出しますが近接フレームの漏洩は利用者が防止）。

## ステップ 4 — シナリオ評価

NPZに複数タグを付与。CCRsやCPNAなどはプロトコルに基づいて収集データを利用者が分類するためのタグです。 `configs/perception_gate.json` はテンプレート。要件を pipeline.json の evaluation に設定し、必要サンプル数、occupancy cell IoU/recall/precision、0–30m・30–60m・60m+のMAE/RMSEで判定。欠落した必須シナリオも拒否します。

https://www.euroncap.com/protocols/
https://www.euroncap.com/media/91710/euro-ncap-protocol-crash-avoidance-frontal-collisions-v11.pdf

これは**認識部分のみ**。車両のAEB/FCW作動、衝突速度、試験速度段、軌跡、照明等の正式試験や採点は別途必要で、2029プロトコルを仮定していません。物体単位のmAP/NDSやTTC評価も未実装。設定値は研究上の仮置きです。

## ステップ 5 — 3 TOPS制約付き反復

```bash
# Ryzen側で、別GPUワーカーが稼働した状態で
python -m maxops.pipeline configs/pipeline.json --agent --holdout
```

`--agent` を付けない場合は固定グリッド探索。各アーキテクチャの理論演算数を見積もり、上限超過は学習前に棄却。30 FPS・3 TOPS・利用率仮定50% = 50 GOP/frame。MACを2演算とする概算で、メモリ転送や実機効率を考慮した車載SoCの保証値ではありません。GPU学習→NPU評価→NPU実行証跡/FP32差分/シナリオGT評価を通過したモデルだけ採用し、基準構造からのIoU低下も制約。P95で順位付けします。holdoutは凍結した最良条件だけで試行し、探索には戻しません。

従来の `lab.py` が採用するNPU証跡はログの `Actually running on NPU` >0 です。SDKにより出力形式が異なり、未確認・EPイベントのみは採用しない設計です。全演算がNPUに載ったことを意味しません。AI AnalyzerのBF16診断で確認し、ログ形式が異なる場合は解析器を調整してください。推論P95は同期run単体（カメラ取得・前後処理除外）。

## ステップ 6 — 監視

```bash
python -m maxops.dashboard --root campaigns --port 8765
```
ブラウザで http://127.0.0.1:8765 。遠隔からは SSH ローカルポートフォワード推奨。読み取り専用、5秒更新のローカルHTTPサーバーであり、公開Webサービスではありません。各試行の状態、最良P95、IoU、距離、GOP、シナリオを表示します。

## 合成データで接続確認

```bash
python examples/make_training_demo.py
# Terminal 1 (実験用、GPUがなければCPUを明示)
python -m maxops.queue --queue shared/queue --dataset data/scene_dataset --epochs 3 --device cpu
# Terminal 2 (CPU検証のみ。AMD SDKで実機評価する場合は --cpu-only を外す)
python -m maxops.pipeline configs/pipeline.json --cpu-only --holdout
# Terminal 3
python -m maxops.dashboard
```

合成データはインターフェース確認用であり、3エポックで精度基準に達する保証はありません。精度が不足していれば候補は採用されません。

## 実機なしの検証（Step 7）

`--cpu-only` を指定すると学習・学習キュー・ONNX変換・CPU推論・反復精度評価を実行できます。
CPU結果は参考比較専用の `cpu_debug_best.json` に保存し、NPU採用を示す `best.json` は null。
ダッシュボードにもCPUデバッグと明示します。単体の `lab.py run CONFIG --cpu-only` も利用可能です。

- [検証報告・再現手順](docs/validation.md)：実際のPyTorch/ONNX/ORT CPU/QDQ試験、合成データおよび公開PandaSet（5シーン10フレーム）。
- [PandaSet取得ファイルのチェックサム・分割](docs/pandaset_sample.json)：同じ35ファイルをダウンロードし、元データはGitに含めません。
- `python -m unittest discover -s tests -v` で回帰試験。CPU依存は `requirements-cpu.txt`。AMD SDK環境には上書きインストールしないこと。
- GitHub ActionsにCPU試験を追加。PandaSetは少量の簡易教師ラベルによる接続検証であり、実データ精度は不合格。実機NPU、別GPU機材、Claude Code/Qwen実API、AMD Quark量子化は未検証です。

実験ディレクトリと秘密ファイル、モデル重み、データはGit対象外。公開リポジトリにはコード・設定例・検証報告のみ。
