#!/bin/bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

usage() {
  echo "Usage: $0 /path/to/source_folder [--video-batch-size N]" >&2
}

VIDEO_BATCH_SIZE=""

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

SOURCE_ARG="$1"
shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    --video-batch-size)
      if [[ $# -lt 2 ]]; then
        echo "Missing value for --video-batch-size" >&2
        usage
        exit 1
      fi
      VIDEO_BATCH_SIZE="$2"
      shift 2
      ;;
    --video-batch-size=*)
      VIDEO_BATCH_SIZE="${1#*=}"
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if ! SOURCE_FOLDER_PATH="$(realpath "${SOURCE_ARG}")"; then
  echo "Failed to resolve source folder path: ${SOURCE_ARG}" >&2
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
echo "Using mask classes file: ${SOURCE_FOLDER_PATH}/masks_classes.json"
if [[ -n "${VIDEO_BATCH_SIZE}" ]]; then
  echo "Using video batch size: ${VIDEO_BATCH_SIZE}"
fi

cd "${SCRIPT_DIR}"
CMD=(
  docker compose run --rm sam3
  python3 scripts/generate_colmap_masks.py /workspace/source_folder
)

if [[ -n "${VIDEO_BATCH_SIZE}" ]]; then
  CMD+=(--video-batch-size "${VIDEO_BATCH_SIZE}")
fi

"${CMD[@]}"
