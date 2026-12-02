#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

python deploy/preflight.py
python tools/smoke_test_mace.py
python tools/smoke_test_model.py
