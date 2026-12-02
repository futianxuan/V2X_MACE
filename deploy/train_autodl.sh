#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

CONFIG="${1:-v2xvit/hypes_yaml/mace_opv2v.yaml}"
shift || true

if [[ ! -f "${CONFIG}" ]]; then
    echo "Configuration not found: ${CONFIG}" >&2
    exit 2
fi

export V2X_MACE_CONFIG="${CONFIG}"
python deploy/preflight.py --require-data
python -u v2xvit/tools/train.py --hypes_yaml "${CONFIG}" "$@"
