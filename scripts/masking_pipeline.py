from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image


VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".m4v",
    ".mpg",
    ".mpeg",
    ".wmv",
}
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}
MASK_CLASSES_FILE_NAME = "masks_classes.json"


@dataclass(frozen=True)
class SourceLayout:
    source_folder: Path
    images_dir: Path
    image_paths: list[Path]
    mode: str
    mode_reason: str
    mask_classes_file: Path
    mask_text_prompt: str
    masks_dir: Path
    debug_dir: Path


def run_mask_generation(
    source_folder: str | os.PathLike[str],
    *,
    checkpoint_path: str | None = None,
    mode: str = "auto",
    confidence_threshold: float = 0.5,
    video_batch_size: int = 50,
    debug: bool = True,
) -> dict:
    if video_batch_size < 1:
        raise ValueError("video_batch_size must be >= 1")

    layout = resolve_source_layout(source_folder=source_folder, mode=mode)
    layout.masks_dir.mkdir(parents=True, exist_ok=True)
    if debug:
        layout.debug_dir.mkdir(parents=True, exist_ok=True)

    if layout.mode == "image":
        manifest = _run_image_mode(
            layout=layout,
            checkpoint_path=checkpoint_path,
            confidence_threshold=confidence_threshold,
        )
    else:
        manifest = _run_video_mode(
            layout=layout,
            checkpoint_path=checkpoint_path,
            confidence_threshold=confidence_threshold,
            video_batch_size=video_batch_size,
        )

    manifest["video_batch_size"] = video_batch_size
    if debug:
        manifest_path = layout.debug_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        manifest["manifest_path"] = str(manifest_path)
    return manifest


def resolve_source_layout(
    *,
    source_folder: str | os.PathLike[str],
    mode: str,
) -> SourceLayout:
    source_path = Path(source_folder).expanduser().resolve()
    if not source_path.is_dir():
        raise FileNotFoundError(f"Source folder does not exist: {source_path}")

    images_dir = source_path / "images"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing images directory: {images_dir}")

    image_paths = sorted(
        [
            path
            for path in images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=lambda path: path.name.lower(),
    )
    if not image_paths:
        raise ValueError(f"No supported images found in: {images_dir}")
    image_stems = [path.stem for path in image_paths]
    if len(image_stems) != len(set(image_stems)):
        raise ValueError(
            "Image stems must be unique because masks are written as <stem>.png."
        )

    mask_classes_file = source_path / MASK_CLASSES_FILE_NAME
    mask_text_prompt = load_mask_text_prompt(mask_classes_file)
    resolved_mode, mode_reason = detect_mode(source_path=source_path, mode=mode)

    return SourceLayout(
        source_folder=source_path,
        images_dir=images_dir,
        image_paths=image_paths,
        mode=resolved_mode,
        mode_reason=mode_reason,
        mask_classes_file=mask_classes_file,
        mask_text_prompt=mask_text_prompt,
        masks_dir=source_path / "masks",
        debug_dir=source_path / "mask_debug",
    )


def detect_mode(*, source_path: Path, mode: str) -> tuple[str, str]:
    if mode not in {"auto", "image", "video"}:
        raise ValueError(f"Unsupported mode: {mode}")

    top_level_videos = sorted(
        [
            path
            for path in source_path.iterdir()
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        ],
        key=lambda path: path.name.lower(),
    )

    if mode == "image":
        return "image", "forced by CLI"
    if mode == "video":
        return "video", "forced by CLI"

    if len(top_level_videos) == 1:
        return "video", f"found source video {top_level_videos[0].name}"
    if len(top_level_videos) > 1:
        raise ValueError(
            "Auto mode is ambiguous because multiple top-level videos were found. "
            "Use --mode image or --mode video explicitly."
        )
    return "image", "no top-level source video found"


def load_mask_text_prompt(mask_classes_file: Path) -> str:
    try:
        payload = json.loads(mask_classes_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in mask classes file: {mask_classes_file}") from exc

    if not isinstance(payload, dict):
        raise ValueError(
            f"Mask classes file must contain a JSON object: {mask_classes_file}"
        )

    mask_text_prompt = payload.get("mask_text_prompt")
    if not isinstance(mask_text_prompt, str):
        raise ValueError(
            f"'mask_text_prompt' must be a string in {mask_classes_file}"
        )

    normalized_prompt = mask_text_prompt.strip()
    if not normalized_prompt:
        raise ValueError(
            f"'mask_text_prompt' must not be empty in {mask_classes_file}"
        )

    return normalized_prompt


def _run_image_mode(
    *,
    layout: SourceLayout,
    checkpoint_path: str | None,
    confidence_threshold: float,
) -> dict:
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_sam3_image_model(
        checkpoint_path=checkpoint_path,
        load_from_HF=checkpoint_path is None,
        device=device,
    )
    processor = Sam3Processor(
        model,
        device=device,
        confidence_threshold=confidence_threshold,
    )

    frame_entries = []
    for image_path in layout.image_paths:
        excluded_mask, detection_count = _predict_image_exclusion_mask(
            processor=processor,
            image_path=image_path,
            prompt=layout.mask_text_prompt,
            confidence_threshold=confidence_threshold,
        )
        mask_path = layout.masks_dir / f"{image_path.stem}.png"
        _write_colmap_mask(mask_path=mask_path, excluded_mask=excluded_mask)
        frame_entries.append(
            {
                "image": image_path.name,
                "mask": mask_path.name,
                "excluded_pixels": int(excluded_mask.sum()),
                "detections": detection_count,
                "mask_text_prompt": layout.mask_text_prompt,
            }
        )

    return _build_manifest(layout=layout, frame_entries=frame_entries)


def _predict_image_exclusion_mask(
    *,
    processor,
    image_path: Path,
    prompt: str,
    confidence_threshold: float,
) -> tuple[np.ndarray, int]:
    with Image.open(image_path) as image:
        rgb_image = image.convert("RGB")
        width, height = rgb_image.size
        state = processor.set_image(rgb_image)
        processor.reset_all_prompts(state)
        state = processor.set_text_prompt(prompt=prompt, state=state)
        scores = state["scores"].detach().cpu()
        masks = state["masks"].detach().cpu().numpy()

        keep = scores >= confidence_threshold
        selected_masks = masks[keep.numpy()] if len(masks) else np.zeros(
            (0, 1, height, width), dtype=bool
        )
        merged_mask = np.zeros((height, width), dtype=bool)
        if selected_masks.size:
            if selected_masks.ndim == 4:
                merged_mask |= selected_masks[:, 0].any(axis=0)
            else:
                merged_mask |= selected_masks.any(axis=0)

    return merged_mask, int(selected_masks.shape[0])


def _run_video_mode(
    *,
    layout: SourceLayout,
    checkpoint_path: str | None,
    confidence_threshold: float,
    video_batch_size: int,
) -> dict:
    from sam3.model_builder import build_sam3_video_predictor

    if not torch.cuda.is_available():
        raise RuntimeError("Video mode requires CUDA for the SAM3 video predictor.")

    predictor = build_sam3_video_predictor(
        checkpoint_path=checkpoint_path,
    )

    merged_masks = {
        image_path.name: np.zeros(_load_image_size(image_path)[::-1], dtype=bool)
        for image_path in layout.image_paths
    }
    for image_path in layout.image_paths:
        mask_path = layout.masks_dir / f"{image_path.stem}.png"
        _write_colmap_mask(mask_path=mask_path, excluded_mask=merged_masks[image_path.name])

    chunks = list(_iter_video_chunks(layout.image_paths, video_batch_size))

    frame_detection_counts = {image_path.name: 0 for image_path in layout.image_paths}

    for chunk_start, chunk_image_paths in chunks:
        with _build_video_chunk_dir(chunk_image_paths) as chunk_dir:
            session = predictor.start_session(resource_path=str(chunk_dir))
            session_id = session["session_id"]
            try:
                predictor.add_prompt(
                    session_id=session_id,
                    frame_idx=0,
                    text=layout.mask_text_prompt,
                )
                for result in predictor.propagate_in_video(
                    session_id=session_id,
                    propagation_direction="forward",
                    start_frame_idx=0,
                    max_frame_num_to_track=len(chunk_image_paths),
                ):
                    frame_index = chunk_start + result["frame_index"]
                    outputs = result["outputs"]
                    image_name = layout.image_paths[frame_index].name
                    exclusion_mask = _mask_from_video_outputs(
                        outputs=outputs,
                        image_shape=merged_masks[image_name].shape,
                        confidence_threshold=confidence_threshold,
                    )
                    merged_masks[image_name] |= exclusion_mask
                    frame_detection_counts[image_name] += int(
                        _count_video_detections(
                            outputs=outputs,
                            confidence_threshold=confidence_threshold,
                        )
                    )
                    mask_path = (
                        layout.masks_dir / f"{layout.image_paths[frame_index].stem}.png"
                    )
                    _write_colmap_mask(
                        mask_path=mask_path,
                        excluded_mask=merged_masks[image_name],
                    )
            finally:
                predictor.close_session(session_id=session_id)

    frame_entries = []
    for image_path in layout.image_paths:
        excluded_mask = merged_masks[image_path.name]
        mask_path = layout.masks_dir / f"{image_path.stem}.png"
        _write_colmap_mask(mask_path=mask_path, excluded_mask=excluded_mask)
        frame_entries.append(
            {
                "image": image_path.name,
                "mask": mask_path.name,
                "excluded_pixels": int(excluded_mask.sum()),
                "detections": frame_detection_counts[image_path.name],
                "mask_text_prompt": layout.mask_text_prompt,
            }
        )

    manifest = _build_manifest(layout=layout, frame_entries=frame_entries)
    manifest["video_chunk_count"] = len(chunks)
    manifest["video_chunk_size"] = video_batch_size
    return manifest


def _iter_video_chunks(
    image_paths: list[Path], video_batch_size: int
) -> Iterable[tuple[int, list[Path]]]:
    for start in range(0, len(image_paths), video_batch_size):
        yield start, image_paths[start : start + video_batch_size]


class _build_video_chunk_dir:
    def __init__(self, image_paths: list[Path]):
        self.image_paths = image_paths
        self.temp_dir: tempfile.TemporaryDirectory[str] | None = None

    def __enter__(self) -> Path:
        self.temp_dir = tempfile.TemporaryDirectory(prefix="sam3_video_chunk_")
        chunk_dir = Path(self.temp_dir.name)
        for image_path in self.image_paths:
            (chunk_dir / image_path.name).symlink_to(image_path)
        return chunk_dir

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.temp_dir is not None:
            self.temp_dir.cleanup()


def _mask_from_video_outputs(
    *,
    outputs: dict,
    image_shape: tuple[int, int],
    confidence_threshold: float,
) -> np.ndarray:
    out_binary_masks = np.asarray(outputs["out_binary_masks"], dtype=bool)
    if out_binary_masks.size == 0:
        return np.zeros(image_shape, dtype=bool)

    out_probs = np.asarray(outputs["out_probs"], dtype=float)
    keep = out_probs >= confidence_threshold
    if not keep.any():
        return np.zeros(out_binary_masks.shape[-2:], dtype=bool)
    return out_binary_masks[keep].any(axis=0)


def _count_video_detections(*, outputs: dict, confidence_threshold: float) -> int:
    out_probs = np.asarray(outputs["out_probs"], dtype=float)
    if out_probs.size == 0:
        return 0
    return int((out_probs >= confidence_threshold).sum())


def _load_image_size(image_path: Path) -> tuple[int, int]:
    with Image.open(image_path) as image:
        return image.size


def _write_colmap_mask(*, mask_path: Path, excluded_mask: np.ndarray) -> None:
    if excluded_mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask for {mask_path}, got shape {excluded_mask.shape}")
    keep_mask = np.where(excluded_mask, 0, 255).astype(np.uint8)
    Image.fromarray(keep_mask, mode="L").save(mask_path)


def _build_manifest(*, layout: SourceLayout, frame_entries: list[dict]) -> dict:
    return {
        "source_folder": str(layout.source_folder),
        "images_dir": str(layout.images_dir),
        "masks_dir": str(layout.masks_dir),
        "mask_classes_file": str(layout.mask_classes_file),
        "mask_text_prompt": layout.mask_text_prompt,
        "mode": layout.mode,
        "mode_reason": layout.mode_reason,
        "num_images": len(layout.image_paths),
        "frames": frame_entries,
    }
