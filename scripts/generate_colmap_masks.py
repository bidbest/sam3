from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


THIS_FILE = Path(__file__).resolve()
SAM3_ROOT = THIS_FILE.parents[1]
SCRIPTS_DIR = THIS_FILE.parent
for import_root in (SCRIPTS_DIR, SAM3_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from masking_pipeline import run_mask_generation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate COLMAP-compatible binary keep masks under source_folder/masks "
            "from source_folder/images using SAM3."
        )
    )
    parser.add_argument(
        "source_folder",
        help="Folder containing images/ and optional masks_list.txt",
    )
    parser.add_argument(
        "--checkpoint",
        dest="checkpoint_path",
        default=None,
        help="Optional local SAM3 checkpoint path. If omitted, the script uses Hugging Face download/auth.",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "image", "video"],
        default="auto",
        help="Auto-detect from source_folder contents, or force image/video inference.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Minimum score required before a predicted SAM3 mask is merged into the final exclusion mask.",
    )
    parser.add_argument(
        "--video-batch-size",
        type=int,
        default=50,
        help="Maximum number of frames per video-mode chunk. Only applies in video mode.",
    )
    parser.add_argument(
        "--no-debug",
        action="store_true",
        help="Skip writing source_folder/mask_debug/manifest.json.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    manifest = run_mask_generation(
        args.source_folder,
        checkpoint_path=args.checkpoint_path,
        mode=args.mode,
        confidence_threshold=args.confidence_threshold,
        video_batch_size=args.video_batch_size,
        debug=not args.no_debug,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
