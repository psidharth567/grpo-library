#!/usr/bin/env bash
# Build the training image from the repo root.  Usage: scripts/build.sh [tag]   (default: latest)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec docker build -f docker/Dockerfile -t "${IMAGE_NAME:-grpo-library}:${1:-latest}" .
