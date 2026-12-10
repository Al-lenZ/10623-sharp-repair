#!/usr/bin/env bash
# Take a fresh or restarted EC2 GPU instance to a working SHARP environment. Safe to re-run.
# AMI: Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04); instance: g6.xlarge (1x L4).
#
# Usage (on the instance):
#   export BUCKET=s3://<bucket>
#   export REPO_URL=git@github.com:<org>/sharp-repair.git   # only needed if ~/sharp-repair is missing
#   bash bootstrap.sh 2>&1 | tee ~/bootstrap.log
#   source ~/.sharp_env && source ~/venvs/sharp/bin/activate
set -euo pipefail
: "${BUCKET:?Set BUCKET, e.g. BUCKET=s3://sharp-repair-559169202307}"
REPO_DIR="${REPO_DIR:-$HOME/sharp-repair}"
VENV="${VENV:-$HOME/venvs/sharp}"
CKPT_NAME=sharp_2572gikvuh.pt
CKPT_URL="https://ml-site.cdn-apple.com/models/sharp/$CKPT_NAME"
ML_SHARP_COMMIT=aed6527
t_start=$SECONDS

echo "== 1/7 GPU and CUDA toolkit"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
# torch 2.8.0 wheels are built for CUDA 12.8 and gsplat compiles with nvcc, so pin the 12.8
# toolkit; recent DLAMIs default to 13.x.
CUDA_HOME=/usr/local/cuda-12.8
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  echo "!! $CUDA_HOME/bin/nvcc not found. Toolkits on this AMI:"; ls -d /usr/local/cuda-* || true
  exit 1
fi
# Ubuntu's ~/.bashrc returns early for non-interactive shells, so keep the env in its own file
# and source that file from ~/.bashrc; non-interactive jobs can source ~/.sharp_env directly.
cat > ~/.sharp_env <<EOF
export CUDA_HOME=$CUDA_HOME
export PATH=\$CUDA_HOME/bin:\$HOME/.local/bin:\$PATH
export LD_LIBRARY_PATH=\$CUDA_HOME/lib64:\${LD_LIBRARY_PATH:-}
export TORCH_CUDA_ARCH_LIST=8.9   # L4 / L40S; compiling for every arch is very slow
export BUCKET=$BUCKET
export SHARP_BUCKET=${BUCKET#s3://}
export SHARP_CKPT=$REPO_DIR/checkpoints/$CKPT_NAME
EOF
grep -q 'sharp_env' ~/.bashrc || echo '[ -f ~/.sharp_env ] && . ~/.sharp_env' >> ~/.bashrc
export CUDA_HOME PATH="$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}" TORCH_CUDA_ARCH_LIST=8.9
nvcc --version | tail -n 1

echo "== 2/7 uv, tmux, htop"
command -v tmux >/dev/null && command -v htop >/dev/null \
  || { sudo apt-get update -qq && sudo apt-get install -y -qq tmux htop; }
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

echo "== 3/7 repo"
if [[ ! -d "$REPO_DIR" ]]; then
  : "${REPO_URL:?Set REPO_URL (or rsync the repo to $REPO_DIR first)}"
  git clone --recurse-submodules "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"
[[ -f third_party/ml-sharp/pyproject.toml ]] || git submodule update --init --recursive
got=$(git -C third_party/ml-sharp rev-parse --short=7 HEAD 2>/dev/null || echo unknown)
[[ "$got" == "$ML_SHARP_COMMIT" ]] || echo "!! ml-sharp is at $got, expected $ML_SHARP_COMMIT"

echo "== 4/7 Python 3.13 venv at $VENV"
[[ -x "$VENV/bin/python" ]] || uv venv --python 3.13 "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
# requirements.txt contains `-e .`, so it must be installed from inside the ml-sharp folder.
(cd third_party/ml-sharp && uv pip install -q -r requirements.txt)
uv pip install -q -e ".[eval,inpaint,dev]" ninja   # ninja: needed for gsplat's JIT kernel build
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"

echo "== 5/7 checkpoint"
mkdir -p checkpoints
if [[ ! -s "checkpoints/$CKPT_NAME" ]]; then
  if ! aws s3 cp --only-show-errors "$BUCKET/checkpoints/$CKPT_NAME" "checkpoints/$CKPT_NAME"; then
    curl -L --fail --retry 5 -o "checkpoints/$CKPT_NAME.part" "$CKPT_URL"
    mv "checkpoints/$CKPT_NAME.part" "checkpoints/$CKPT_NAME"
    aws s3 cp --only-show-errors "checkpoints/$CKPT_NAME" "$BUCKET/checkpoints/$CKPT_NAME"
  fi
fi

echo "== 6/7 checkpoint sha256"
sha256sum "checkpoints/$CKPT_NAME"

echo "== 7/7 gsplat kernel compile (slow the first time; cached in ~/.cache/torch_extensions)"
python - <<'EOF'
import time

import torch
from sharp.utils.gaussians import Gaussians3D
from sharp.utils.gsplat import GSplatRenderer

t0 = time.time()
n, dev = 64, torch.device("cuda")
g = Gaussians3D(
    mean_vectors=torch.randn(1, n, 3, device=dev) * 0.1 + torch.tensor([0.0, 0.0, 2.0], device=dev),
    singular_values=torch.full((1, n, 3), 0.02, device=dev),
    quaternions=torch.tensor([1.0, 0, 0, 0], device=dev).expand(1, n, 4).contiguous(),
    colors=torch.rand(1, n, 3, device=dev),
    opacities=torch.full((1, n), 0.9, device=dev),
)
K = torch.tensor([[100.0, 0, 32, 0], [0, 100.0, 32, 0], [0, 0, 1, 0], [0, 0, 0, 1]], device=dev)
out = GSplatRenderer(color_space="linearRGB")(g, torch.eye(4, device=dev)[None], K[None], 64, 64)
torch.cuda.synchronize()
print(f"gsplat OK: compile+render {time.time() - t0:.1f}s, alpha max {out.alpha.max().item():.3f}")
EOF

echo "== bootstrap done in $(( (SECONDS - t_start) / 60 )) min $(( (SECONDS - t_start) % 60 )) s"
