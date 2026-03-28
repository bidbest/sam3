#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

usage() {
  echo "Usage: $0 /path/to/source_folder" >&2
}

if [[ $# -ne 1 ]]; then
  usage
  exit 1
fi

if ! SOURCE_FOLDER_PATH="$(realpath "$1")"; then
  echo "Failed to resolve source folder path: $1" >&2
  exit 1
fi

if [[ ! -d "${SOURCE_FOLDER_PATH}" ]]; then
  echo "Source folder does not exist or is not a directory: ${SOURCE_FOLDER_PATH}" >&2
  exit 1
fi

export SOURCE_FOLDER_PATH
export TORCH_CACHE_PATH="${REPO_ROOT}/torch_cache"

mkdir -p "${TORCH_CACHE_PATH}"

echo "Using repo root: ${REPO_ROOT}"
echo "Using source folder mount: ${SOURCE_FOLDER_PATH}"
echo "Using container source path: /workspace/source_folder"
echo "Using cache path: ${TORCH_CACHE_PATH}"

cd "${SCRIPT_DIR}"
docker compose run --rm sam3 \
  python3 scripts/generate_colmap_masks.py /workspace/source_folder
