#!/usr/bin/env bash
set -euo pipefail

# Universal single-NPU container launcher for Ascend Atlas A2 (910B), A3 (910C), and A5 (950DT).
# Usage:
#   IMAGE=<ascend-pytorch-image> [NPU_ID=0] [RUNTIME=auto] [MODE=all] bash scripts/run_ascend_container.sh
#
# Modes:
#   all   - run unit tests + comprehensive benchmark (default)
#   test  - run unit tests only
#   bench - run comprehensive benchmark only
#   small - run small-model preset benchmark

IMAGE="${IMAGE:?Please set IMAGE=<your Ascend PyTorch/torch_npu image>}"
NPU_ID="${NPU_ID:-0}"
MODE="${MODE:-all}"
RUNTIME="${RUNTIME:-auto}"
OUT_DIR="${OUT_DIR:-$PWD/benchmarks}"
mkdir -p "$OUT_DIR"

if [[ "$RUNTIME" == "auto" ]]; then
  if command -v docker >/dev/null 2>&1; then
    RT_CMD=(docker)
  elif command -v nerdctl >/dev/null 2>&1; then
    RT_CMD=(nerdctl -n k8s.io)
  else
    echo "ERROR: neither docker nor nerdctl found." >&2
    exit 1
  fi
elif [[ "$RUNTIME" == "nerdctl" ]]; then
  RT_CMD=(nerdctl -n k8s.io)
else
  RT_CMD=("$RUNTIME")
fi

dev_args=()
mounted_devs=()
seen_devs=" "
# Common Ascend character devices + A2/A3 (/dev/devmm_svm) + A5 (/dev/ummu*, /dev/uburma*).
for dev in "/dev/davinci${NPU_ID}" /dev/davinci_manager /dev/hisi_hdc /dev/devmm_svm /dev/ummu* /dev/uburma* /dev/ummu/* /dev/uburma/*; do
  if [[ -c "$dev" && "$seen_devs" != *" $dev "* ]]; then
    seen_devs+="$dev "
    dev_args+=(--device "$dev:$dev")
    mounted_devs+=("$dev")
  fi
done

if [[ ! -c "/dev/davinci${NPU_ID}" ]]; then
  echo "ERROR: /dev/davinci${NPU_ID} not found." >&2
  exit 1
fi

# Never mount host /usr/lib64 into Ubuntu/openEuler containers (avoids glibc mismatch).
vol_args=()
for path in /usr/local/Ascend/driver /usr/local/dcmi /usr/bin/urma_admin /etc/ascend_install.info /usr/local/bin/npu-smi /etc/hixlep; do
  if [[ -e "$path" ]]; then
    vol_args+=(-v "$path:$path:ro")
  fi
done

CONTAINER_CMD='
set -euo pipefail
python3 -c "import torch, torch_npu; from infergen.ascend import get_ascend_generation; print(\"torch:\", torch.__version__, \"torch_npu:\", torch_npu.__version__, \"dev:\", torch.npu.get_device_name(0), \"gen:\", get_ascend_generation())"
case "'"$MODE"'" in
  test)
    python3 tests/rules.py
    python3 tests/states.py
    python3 tests/test_ascend_adaptation.py
    ;;
  small)
    python3 benchmarks/bench_small_models.py --preset npu --device npu --dtype bf16 --out /workspace_out/npu_small_results.json
    ;;
  bench)
    python3 benchmarks/bench_ascend_comprehensive.py --device npu --dtype bf16 --out /workspace_out/npu_comprehensive.json
    ;;
  all)
    python3 tests/rules.py
    python3 tests/states.py
    python3 tests/test_ascend_adaptation.py
    python3 benchmarks/bench_ascend_comprehensive.py --device npu --dtype bf16 --out /workspace_out/npu_comprehensive.json
    ;;
  *)
    echo "Unknown MODE='"$MODE"' (use test|small|bench|all)" >&2
    exit 2
    ;;
esac
'

echo "Launching InferGen-Ascend on NPU ${NPU_ID} using ${RT_CMD[*]} ($IMAGE)..."
echo "Mounted NPU devices: ${mounted_devs[*]}"
exec "${RT_CMD[@]}" run --rm --shm-size 16g \
  "${dev_args[@]}" \
  "${vol_args[@]}" \
  -v "$PWD:/workspace_eval" \
  -v "$OUT_DIR:/workspace_out" \
  --workdir /workspace_eval \
  -e PYTHONPATH=/workspace_eval \
  -e INFERGEN_DEVICE=npu \
  -e ASCEND_SLOG_PRINT_TO_STDOUT=0 \
  --entrypoint /bin/bash \
  "$IMAGE" -lc "$CONTAINER_CMD"
