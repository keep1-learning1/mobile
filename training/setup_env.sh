#!/usr/bin/env bash
set -euo pipefail

# One-command training environment setup for smolvla/baseline training.
# Run from repo root:
#   bash training/setup_env.sh
#
# Optional env vars:
#   VENV_NAME=.venv_smolvla
#   PYTHON_BIN=python3
#   INSTALL_LEROBOT=1
#   LEROBOT_SPEC="git+https://github.com/huggingface/lerobot.git"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

VENV_NAME="${VENV_NAME:-.venv_smolvla}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
INSTALL_LEROBOT="${INSTALL_LEROBOT:-1}"
LEROBOT_SPEC="${LEROBOT_SPEC:-git+https://github.com/huggingface/lerobot.git}"
PIP_TIMEOUT="${PIP_TIMEOUT:-300}"
SKIP_PIP_UPGRADE="${SKIP_PIP_UPGRADE:-0}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "[ERROR] Python binary not found: ${PYTHON_BIN}"
  echo "Set PYTHON_BIN explicitly, e.g.: PYTHON_BIN=python3.10 bash training/setup_env.sh"
  exit 1
fi

echo "[1/5] Creating virtual environment: ${VENV_NAME}"
"${PYTHON_BIN}" -m venv "${VENV_NAME}"

if [[ ! -f "${VENV_NAME}/bin/activate" ]]; then
  echo "[ERROR] ${VENV_NAME}/bin/activate not found."
  echo "This usually means python venv support is missing (ensurepip unavailable)."
  echo "On Ubuntu/Debian, install it and rerun:"
  echo "  sudo apt install python3-venv"
  echo "or (for a specific version):"
  echo "  sudo apt install python3.10-venv"
  exit 1
fi

echo "[2/5] Activating virtual environment"
# shellcheck disable=SC1090
source "${VENV_NAME}/bin/activate"

echo "[3/5] Upgrading pip/setuptools/wheel"
if [[ "${SKIP_PIP_UPGRADE}" == "1" ]]; then
  echo "      SKIP_PIP_UPGRADE=1, skipping."
else
  python -m pip install --default-timeout "${PIP_TIMEOUT}" --upgrade pip setuptools wheel
fi

echo "[4/5] Installing training requirements"
python -m pip install --default-timeout "${PIP_TIMEOUT}" -r training/requirements_train.txt

if [[ "${INSTALL_LEROBOT}" == "1" ]]; then
  PY_VER="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  if python - <<'PY'
import sys
raise SystemExit(0 if sys.version_info >= (3, 12) else 1)
PY
  then
    echo "[5/5] Installing lerobot: ${LEROBOT_SPEC}"
    python -m pip install --default-timeout "${PIP_TIMEOUT}" "${LEROBOT_SPEC}"
  else
    echo "[5/5] Skipping lerobot install: current Python is ${PY_VER}, but lerobot requires >= 3.12."
    echo "      Use INSTALL_LEROBOT=0 for baseline-only training, or recreate env with Python 3.12+."
  fi
else
  echo "[5/5] Skipping lerobot install (INSTALL_LEROBOT=${INSTALL_LEROBOT})"
fi

echo
echo "Setup complete."
echo "Activate env:"
echo "  source ${VENV_NAME}/bin/activate"
echo
echo "Quick data check:"
echo "  python training/inspect_hdf5_fast.py --data collected_data --max 2"
echo
echo "Train (smolvla via lerobot, fallback to baseline if unavailable):"
echo "  python training/train_smolvla.py --data collected_data --out-dir training/checkpoints --epochs 20"
