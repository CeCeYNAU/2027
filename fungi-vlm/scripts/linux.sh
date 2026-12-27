#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ $# -eq 0 ]]; then
  set -- doctor --config configs/workstation_8b.yaml --dual
fi
exec .venv/bin/python -u -m fungi "$@"
