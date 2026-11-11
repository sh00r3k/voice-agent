#!/usr/bin/env bash
# Build the model-gpu venv on the GPU machine (WSL2, CUDA driver from Windows). Idempotent.
#   deploy/model-gpu/setup.sh [venv dir, default ~/voice-stand/venv]
set -euo pipefail

here="$(CDPATH= cd -- "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
venv="${1:-$HOME/voice-stand/venv}"
torch_index="${TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"

[ -x "$venv/bin/python" ] || python3 -m venv "$venv"
"$venv/bin/pip" install --upgrade --quiet pip
"$venv/bin/pip" install --quiet torch torchaudio --index-url "$torch_index"
"$venv/bin/pip" install --quiet -r "$here/requirements.txt"
"$venv/bin/python" -c 'import torch; assert torch.cuda.is_available(), "CUDA not visible"; print("cuda", torch.cuda.get_device_name(0))'
