# CPU validation report — 2026-12-20 (JST)

## Environment and scope

Linux / Python 3.12, NumPy 2.5.5, PyTorch 2.16.0+cpu, ONNX 1.24.0,
ONNX Runtime 1.32.0. ORT reported CPUExecutionProvider and
AzureExecutionProvider; VitisAIExecutionProvider was absent.
The experiments below are engineering smoke tests, not NPU benchmarks.
CPU latency is shared-host diagnostic data and is not a hardware purchasing
or performance claim.

## Reproduce

Use a separate CPU virtual environment, never overwrite AMD's SDK ORT.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-cpu.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m unittest discover -s tests -v
python examples/make_training_demo.py
```

Copy configs/pipeline.json into, for example, configs/cpu-debug.json;
set rounds=2, grid=[{"width":8},{"width":24}], train_timeout_sec=120,
npu.warmup=3, npu.runs=12, npu.eval_limit=8, npu.timeout_sec=60.
Keep architecture and dataset paths relative to configs/.
Use a fresh queue and output directory for each experiment.

```bash
# Terminal 1
python -m maxops.queue --queue shared/queue --dataset data/scene_dataset --device cpu --epochs 20 --batch 8
# Terminal 2
python -m maxops.pipeline configs/cpu-debug.json --cpu-only --holdout
# Terminal 3
python -m maxops.dashboard
```

CPU mode measures a baseline and a separate repeat inference, comparing every
output. It writes best.json=null and cpu_debug_best.json for a diagnostic
ranking only. The latter may fail application-quality gates; inspect
evaluation.pass, failures and quality_pass. No CPU measurement can be
eligible for NPU deployment. Holdout is not used in candidate selection.

## Real public dataset

PandaSet (Scale AI and Hesai), CC BY 4.0. Official dataset:
https://pandaset.org/ ; coordinate definitions:
https://github.com/scaleapi/pandaset-devkit .
A community-hosted mirror was used to obtain only the selected files over
HTTP ranges: https://huggingface.co/datasets/georghess/pandaset .
The original ZIP is approximately 44.5 GB. No original images, point clouds
or weights are committed. docs/pandaset_sample.json records the actual
35 source file checksums and conversion summary.

```bash
pip install remotezip
python examples/fetch_pandaset_smoke.py data/pandaset
python examples/pandaset_points.py data/pandaset
python -m maxops.pandaset data/pandaset data/pandaset_bev \
  --scenes 001 002 003 004 005 --frames 0 20 --height 2.0
```

The decoder inspects the known legacy numeric pickle layout without executing
pickle instructions; it rejects unsupported layouts. For other dataset
releases, use an approved trusted conversion to plain NPY xyz arrays.
PandaSet raw points are in world coordinates. The adapter transforms them
to a camera-aligned vehicle-like BEV frame, projects a fixed ground-plane LUT,
and creates weak height-based occupancy/distance labels only on observed,
camera-projectable cells. This is NOT official semantic occupancy ground
truth, vehicle mAP/NDS, free-space truth, or a Euro NCAP score. The 2 m
camera height and fixed orientation are approximations; actual vehicle
pitch and terrain change. Geometry was inspected on the tiny sample,
including the holdout, so it is not a blinded accuracy evaluation.

| Split | Scene | Frames |
|---|---|---|
| train | 001 | 00, 20 |
| validation | 002 | 00, 20 |
| calibration | 003 | 00, 20 |
| eval | 004 | 00, 20 |
| holdout | 005 | 00, 20 |

To repeat the real dataset campaign, change dataset to ../data/pandaset_bev,
use a fresh queue and output, set eval_limit/calibration_limit=2,
and run the worker on data/pandaset_bev with --epochs 30 --batch 2.
The grid is 32x32, X=[2,34] m, Y=[-16,16] m and image 64x96 RGB.
Only two training images are available: engineering integration only.

## Results

Final training changes: float32 projection weights, normalized 30 m
distance regression with positive initial bias, bounded training-only class
weights, soft foreground Dice loss excluding unknown cells.

Actual end-to-end CPU queue -> train -> static ONNX -> repeated ORT ->
metric -> search -> fixed-candidate holdout, not mocked. Three widths in
each campaign. Table omits latency because the last two campaigns ran
concurrently on shared compute.

| Dataset | Width | Eval IoU | Recall | Distance RMSE (m) | Quality gate |
|---|---:|---:|---:|---:|---|
| synthetic | 16 | 0.770 | 0.898 | 1.313 | pass |
| synthetic | 8 | 0.553 | 0.871 | 3.957 | pass |
| synthetic | 24 | 0.762 | 0.874 | 1.678 | pass |
| PandaSet | 16 | 0.000 | 0.000 | 8.004 | fail |
| PandaSet | 8 | 0.000 | 0.000 | 10.941 | fail |
| PandaSet | 24 | 0.000 | 0.000 | 7.260 | fail |

Synthetic split sizes 48/16/16/16/16, eval and holdout first 8 each.
Selected width 16 (diagnostic ranking), holdout IoU 0.780, recall 0.905,
RMSE 1.362 m, quality passed. PandaSet diagnosis selected width 8 by
CPU latency and relative score; holdout IoU/recall 0, RMSE 11.450 m,
quality failed. It is not a valid model and was never NPU-eligible.
First real-data trial had distance RMSE roughly 25–26 m; scaling and
initialization improved distance but foreground collapse remains.
Even on training scenes the intermediate model predicted only background.
The tiny sample, weak labels, architecture and training need further
investigation; more diverse scenes and true occupancy labels are required.
Never tune production accuracy thresholds to force acceptance.

The generic ORT QDQ calibration uses only calibration samples (not Quark
XINT8). Compare with `python -m examples.validate_cpu MODEL data/pandaset_bev data/qdq`.
It confirms quantized graph creation, ONNX checking, actual CPU inference,
finite outputs, per-output numerical comparison, and task metrics. It does
not establish that the AMD NPU supports this graph.

Real no-NPU fallback tested on an exported ONNX using BF16 requested
without AMD EP: trial status error, eligible false, best.json null.
Unit/integration suite includes actual PyTorch forward/backward, training,
ONNX export/checker, PyTorch vs ORT parity, QDQ CPU graph/inference, repeated
ORT subprocess, leakage with changed labels and batch axis, rigid geometry,
reserved tags, nonfinite gates, diagnostic-only log evidence, mock Claude
contract and timeout, queue, budget, selection and read-only dashboard.
GitHub Actions workflow runs the CPU suite on push/PR (not a hardware test).

## Open acceptance items

- Run Ryzen AI SDK quicktest on actual AI Max PRO/XDNA2, verify EP evidence,
  partitioning, unsupported ops, BF16/Quark XINT8, true P95/P99 and power.
- Test separate GPU machine and shared queue, permissions, cancellation and
  lifecycle; CPU worker only was executed here.
- Connect actual Claude Code and separate Qwen Anthropic-compatible server;
  only the CLI contract/parser were tested, not actual API communication.
- Generated rewrite sandbox execution was not possible in this host
  (bubblewrap network namespace rejected). No unsafe fallback was used.
- Scale real dataset and obtain calibrated occupancy labels, evaluate
  scenario coverage and independently blinded holdout, then tune architecture.
