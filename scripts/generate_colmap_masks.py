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


DEFAULT_MASK_CLASSES = {
    "mask_text_prompt": "people, car",
}
MASK_CLASSES_FILE_NAME = "masks_classes.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Generate COLMAP-compatible binary keep masks under source_folder/masks "
            "from source_folder/images using SAM3."
        )
    )
    parser.add_argument(
        "source_folder",
        help="Folder containing images/ and an optional masks_classes.json prompt config.",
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
    source_folder = Path(args.source_folder).expanduser().resolve()
    mask_classes_file = source_folder / MASK_CLASSES_FILE_NAME
    if not mask_classes_file.exists():
        mask_classes_file.write_text(
            json.dumps(DEFAULT_MASK_CLASSES, indent=2) + "\n",
            encoding="utf-8",
        )

    manifest = run_mask_generation(
        source_folder,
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
