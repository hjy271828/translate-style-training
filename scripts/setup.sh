#!/usr/bin/env bash
# 服务器环境：安装 uv 和全部依赖，检查 GPU。
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv sync --all-extras
uv run python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count())"
