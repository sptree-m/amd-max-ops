# BEV NPU Lab — v0.1

AMD Ryzen AI Max / Ubuntu 24.04 向け。Claude Code を別サーバーの Qwen に接続し、既存の学習済み ONNX BEV モデルを対象に、BF16/INT8 コンパイル設定探索・実機計測・精度判定・グラフ書換えを反復する研究用プロトタイプです。運転制御や公道試験にそのまま使うものではありません。

## 1. 導入前提

- Ryzen AI Max 実機、Ubuntu 24.04、対応カーネル/ドライバ、AMD Ryzen AI Software 1.9 系（対象SKUの対応状況をリリースノートで確認）
- Ryzen AI SDKの専用 Python 3.12 仮想環境。通常の pip で onnxruntime を再インストールすると AMD EP が消える場合があります。
- AMD Quark（SDK指定のバージョン）、onnx、numpy
- 既に Qwen に接続できる Claude Code CLI。Qwen APIは Anthropic Messages互換のゲートウェイが必要。OpenAI互換 /v1/chat/completions のみのサーバーなら変換ゲートウェイが必要。
- 自動コード実行は Linux bubblewrap とユーザー名前空間が必要。専用の非root実験アカウント/VMを推奨。VMのNPUパススルー可否は別途確認。

AMDの導入手順（ドライバとSDKの配布ファイルは機種/版に依存するため同梱しません）：
https://ryzenai.docs.amd.com/en/latest/linux.html

公式手順の quicktest が成功してから実行します。

```bash
source /opt/xilinx/xrt/setup.sh
source /path/to/ryzen-ai-venv/bin/activate
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:${RYZEN_AI_INSTALLATION_PATH}/onnxruntime/lib/:${LD_LIBRARY_PATH:-}"
python lab.py check
python -m unittest discover -s tests -v
```

check は EP 登録と xrt-smi の表示を確認するだけです。実際のNPU動作はAMD quicktestおよび各試行のログで確認します。

## 2. Qwen API

```bash
cp qwen.env.example qwen.env
chmod 600 qwen.env
# qwen.env を既に動いているClaude Codeの接続設定に合わせて編集
source qwen.env
claude --bare -p --tools "" --disallowedTools "mcp__*" --model "$ANTHROPIC_MODEL" "Reply OK"
```

APIキーは設定ファイルにのみ保存し、Gitへ登録しないこと。組織内の許可済みQwenエンドポイントのみ設定してください。Qwenに送るのはONNX演算子の集計、入出力名、最大20試行の指標だけです。画像・重み・生ログは送信対象外です。ただしClaude Code側・ゲートウェイ側の通信、保存、ログポリシーは別途確認してください。

構造化出力が不安定なQwenでも使いやすいよう、Claude CodeのJSON応答内の本文をJSONとして読み取ります。不正形式はその試行を失敗扱いとし記録します。別モデルへ自動フォールバックしません。CLIは --bare に対応するバージョンが必要です。

## 3. 動作確認用の簡易BEVグラフ

```bash
python examples/make_demo.py
python lab.py run configs/demo.json
```

ランダム画像・Conv・固定Gather投影・BEV Convで構成した小さなグラフ。実際の道路認識や検出精度のベンチマークではありません。CPU基準、BF16 3条件、INT8 4条件を試行します。Gather等のCPUフォールバックは想定されるため、NPUログで実行を立証できない候補を最良モデルに採用しません。

## 4. AIコード生成と自動実行

最初は生成だけ行い、成果物をレビューします。

```bash
python lab.py run configs/demo.json --agent
```

各 proposal-NNN に提案JSONとPython書換えコードが残ります。Qwenに任せるのはONNXの graph rewrite(model) 関数の生成です。PyTorchの任意ファイルを自由に編集するエージェントにはしていません。

自動実行を許可する場合：

```bash
sudo apt install bubblewrap
python lab.py run configs/demo.json --agent --execute-agent-code
```

コードは bubblewrap 内で、ネットワークなし・非root・限定されたファイルマウント・リソース制約付きで実行。NPU評価はホストのSDK環境に戻って行います。UbuntuのAppArmorなどでユーザー名前空間が禁止されている場合、実行は失敗し、非隔離モードへは切り替わりません。セキュリティ機能を無効化しないでください。生成ONNXをランタイムに渡すため完全なセキュリティ境界とは言えません。専用PC/専用アカウント、ネットワーク制限、バックアップ、ディスク容量監視を推奨します。自社モデルは情報管理ルールに従ってください。

自動反復は最良の採用候補の元ONNX（量子化される前のファイル）を親モデルに選び、CPU基準は元のモデルに固定します。全候補は独立したディレクトリへ保存。生成コードは元モデルや評価スクリプトを変更できません。

## 5. 自社/公開BEVモデルの接続

学習済みの PyTorch モデルを、元の研究環境で静的な入力形状・ONNX opset 17 を基本にエクスポートしてください。

```text
data/
  model.onnx
  calibration/0001.npz ...
  eval/0001.npz ...
```

NPZのキーはONNXの入力名と完全一致させます。例：image, intrinsics, extrinsics, temporal_feat。実運用と同じ前処理を使い、校正データと評価データは別シーンに分離してください。完全一致ファイルの混入はツールで検出しますが、近接フレームなどのリークは利用者が防止する必要があります。

```python
import numpy as np
# inputs は実モデルの前処理済み入力、mask は実測/アノテーションGT
np.savez_compressed("data/eval/0001.npz", **inputs, gt__mask=mask)
```

configs/project.json のパスと精度閾値を調整。サンプルの occupancy_metric.py は logits と mask 用のフレーム平均IoUであり、検出mAP/NDS、距離推定誤差等の実評価ではありません。score(outputs, labels) を実タスクに合わせて実装します。戻り値は大きいほど良い有限のスカラーで、max_score_dropと同じ単位。全データセット集計が必要なmAP/NDSの場合は別途公式評価器を適用してください。合成デモの metric=null はFP32出力との数値一致のみ検証し、認識精度とは称しません。

実行：
```bash
python lab.py run configs/project.json --agent --execute-agent-code
```

初期設計では単眼/複眼・時間入力を問いませんが、入出力名・固定shape・dtypeは維持します。動的shape、custom CUDA op、BEVPool等はそのままでは失敗する場合があります。まずNPU対応演算への切り出し・置換が必要です。自動書換えは重み維持型のONNX最適化であり、Backboneや解像度・Depth binsの変更や再学習は未実装です。異なるモデルを同一タスクで比較するにはデータと正式な評価器も揃える必要があります。

## 6. 結果

runs/<timestamp>-<pid>/
- baseline/ CPU FP32出力と測定（固定比較基準）
- manifest.json モデル本体のSHA256とデータの一覧
- config_snapshot.json 条件スナップショット
- 各 trial の worker.log、job.json、result.json、measurement.json、コンパイルキャッシュ
- leaderboard.csv：条件を満たす順にP95で整列
- best.json：採用候補または null
- proposal-NNN：Qwenの書換えコードと提案
- agent-error-NNN.json：失敗理由

NPU判定はAMDのログにある Actually running on NPU > 0 を要求します。プロファイルのEPイベントだけでは内部CPUフォールバックを除外できないため unverified/ep_event_only としてランキング対象外。ログ形式はSDKで変わるため、実機で確認し、必要なら npu_evidence() の解析器を更新してください。確認できた場合も全演算がNPUに載ったことは意味しません。オフロード率はAMD AI Analyzerで確認（BF16のみ、診断用別セッション）。

測定はwarmup後のバッチ1同期runを複数回計測。画像を事前ロードするため、前処理・ROS・カメラ取得・後処理時間はP95に含まれません。処理全体の30FPSや車載性能は別途測定が必要です。

## 7. 参考

- SDK: https://ryzenai.docs.amd.com/en/latest/
- Compilation: https://ryzenai.docs.amd.com/en/latest/modelrun.html
- Quantization: https://quark.docs.amd.com/latest/onnx/config/calibration_datasets.html
- Analyzer: https://ryzenai.docs.amd.com/en/latest/ai_analyzer.html
- CLI: https://code.claude.com/docs/en/cli-reference
- Fast-BEV: https://github.com/Sense-GVT/Fast-BEV
- FastBEV++: https://github.com/ymlab/advanced-fastbev

## 検証状況

Pythonの静的コンパイル、独立ユニットテスト（精度判定、NPUログ判定、ランキング、Qwen応答解析）を実施済み。開発環境にRyzen NPU・AMD ORT・ONNX・Quark・ユーザーのQwen APIがないため、実機・コンパイル・モデル生成・bubblewrap動作・API通信は未検証。実機の quicktest とデモを最初の受入試験とします。
