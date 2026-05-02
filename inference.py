#!/usr/bin/env python3
"""
inference.py  —  end-to-end map-VQA pipeline
═════════════════════════════════════════════
Steps
  1. Locate image patches  (handles both  images/  and  image/  folder names)
  2. Stitch patches into one final image  (stitch_v1)
  3. Load Qwen2.5-VL-7B weights from ./weights/  (downloaded by setup.bash)
  4. Run 3-phase VQA over test.csv  (final_image_to_ans)
  5. Write submission.csv

Usage
  python inference.py /path/to/test_dataset
  python inference.py /path/to/test_dataset --output /path/to/submission.csv
  python inference.py /path/to/test_dataset --grid 14x16   # force stitch grid
  python inference.py /path/to/test_dataset --skip-stitch --stitched-image /my/img.png

Expected dataset layout
  dataset_dir/
  ├── images/          ← or  image/  (typo tolerated)
  │   ├── image_1.png
  │   └── image_2.png
  ├── test.csv
  └── sample_submission.csv
"""

import argparse
import sys
import os
import tempfile
from pathlib import Path

# ── Resolve the script's own directory so sibling modules are importable ──────
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

# ── Local weights (populated by setup.bash) ───────────────────────────────────
LOCAL_WEIGHTS_DIR = SCRIPT_DIR / "weights" / "Qwen2.5-VL-7B-Instruct"


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 — find image folder (handles images/ vs image/ typo)
# ═════════════════════════════════════════════════════════════════════════════

VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

def find_image_folder(dataset_dir: Path) -> Path:
    """Return the folder that contains the patch images.
    Tries  images/  then  image/  then the dataset root itself."""
    for candidate in ("images", "image", ""):
        folder = dataset_dir / candidate if candidate else dataset_dir
        if folder.is_dir():
            imgs = [p for p in folder.iterdir()
                    if p.is_file() and p.suffix.lower() in VALID_EXTS]
            if imgs:
                print(f"  Image folder: {folder}  ({len(imgs)} files)")
                return folder
    raise FileNotFoundError(
        f"No image subfolder (images/ or image/) with supported files found in "
        f"{dataset_dir}"
    )


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — stitch patches
# ═════════════════════════════════════════════════════════════════════════════

def stitch_patches(image_folder: Path, output_path: Path, grid: str | None) -> Path:
    """Call the stitch_v1 pipeline. Returns path to the stitched image."""
    from PIL import Image as PILImage

    # Import stitch_v1 internals
    from stitch_v1 import (
        list_images,
        get_grid_candidates,
        run_pipeline,
        THREE_PART_MSE,
        SELECTED_OVERLAP_PX,
    )
    import stitch_v1

    image_paths = list_images(image_folder)
    N = len(image_paths)
    if N == 0:
        raise FileNotFoundError(f"No images found in {image_folder}")

    images = [PILImage.open(p) for p in image_paths]

    if grid:
        try:
            h_str, w_str = grid.lower().split("x")
            candidates = [(int(h_str), int(w_str))]
        except ValueError:
            raise ValueError(f"--grid must be HxW, e.g. 14x16. Got: {grid!r}")
        if candidates[0][0] * candidates[0][1] != N:
            raise ValueError(
                f"--grid {grid} implies {candidates[0][0]*candidates[0][1]} tiles "
                f"but found {N} images."
            )
        print(f"Images: {N}  (forced grid: {candidates[0][0]}×{candidates[0][1]})")
    else:
        candidates = get_grid_candidates(N)
        print(f"Images: {N}")
        print(f"Grid candidates (squarest first): {candidates}")

    last_error = None
    for n_rows, n_cols in candidates:
        try:
            final_img = run_pipeline(images, image_paths, n_rows, n_cols)
            final_img.save(output_path)
            print(f"\n✓ Stitched → {output_path}  "
                  f"grid={n_rows}×{n_cols}  size={final_img.size}")
            return output_path
        except Exception as exc:
            last_error = exc
            print(f"\n  ✗ {n_rows}×{n_cols} failed: {exc}")
            print("  → trying next candidate …\n")

    raise RuntimeError(
        f"All {len(candidates)} grid candidate(s) failed. Last error: {last_error}"
    )


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3+4 — load model and run VQA
# ═════════════════════════════════════════════════════════════════════════════

def resolve_model_id() -> str:
    """
    Prefer the local weights directory (populated by setup.bash).
    Fall back to HuggingFace Hub ID so the script still works without setup.
    """
    marker = LOCAL_WEIGHTS_DIR / ".download_complete"
    if LOCAL_WEIGHTS_DIR.exists() and marker.exists():
        print(f"  Using local weights: {LOCAL_WEIGHTS_DIR}")
        return str(LOCAL_WEIGHTS_DIR)
    else:
        print(
            f"  Local weights not found at {LOCAL_WEIGHTS_DIR}.\n"
            f"  Falling back to HuggingFace Hub (requires internet).\n"
            f"  Run  bash setup.bash  first for offline use."
        )
        return "Qwen/Qwen2.5-VL-7B-Instruct"


def run_vqa(
    stitched_image: Path,
    test_csv: Path,
    output_csv: Path,
) -> None:
    from final_image_to_ans import QwenVLPipeline, run_inference

    model_id = resolve_model_id()

    print("\n" + "═" * 56)
    print("  Loading Qwen2.5-VL model …")
    print("═" * 56)
    pipe = QwenVLPipeline(model_id=model_id)

    print("\n" + "═" * 56)
    print("  Running VQA inference …")
    print("═" * 56)
    run_inference(
        pipe=pipe,
        image_path=str(stitched_image),
        test_csv_path=str(test_csv),
        out_csv_path=str(output_csv),
    )


# ═════════════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description="End-to-end map stitch + VQA pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "dataset_dir",
        type=Path,
        help="Root of the test dataset (contains images/, test.csv, …).",
    )
    p.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Path for submission.csv. Defaults to <dataset_dir>/submission.csv.",
    )
    p.add_argument(
        "--stitched-image",
        type=Path,
        default=None,
        metavar="PATH",
        help="Save / reuse the stitched image at this path. "
             "Defaults to <dataset_dir>/final_stitched.png.",
    )
    p.add_argument(
        "--skip-stitch",
        action="store_true",
        help="Skip stitching and use an already-existing stitched image "
             "(must be provided via --stitched-image).",
    )
    p.add_argument(
        "--grid",
        type=str,
        default=None,
        metavar="HxW",
        help="Force a specific grid for stitching, e.g. --grid 14x16.",
    )
    return p.parse_args()


def main():
    args = parse_args()

    dataset_dir   = args.dataset_dir.resolve()
    output_csv    = (args.output or dataset_dir / "submission.csv").resolve()
    stitched_path = (args.stitched_image or dataset_dir / "final_stitched.png").resolve()
    test_csv      = dataset_dir / "test.csv"

    if not dataset_dir.is_dir():
        sys.exit(f"ERROR: dataset_dir not found: {dataset_dir}")
    if not test_csv.is_file():
        sys.exit(f"ERROR: test.csv not found: {test_csv}")

    print("=" * 60)
    print("  MAP VQA PIPELINE")
    print("=" * 60)
    print(f"  Dataset : {dataset_dir}")
    print(f"  test.csv: {test_csv}")
    print(f"  Output  : {output_csv}")
    print(f"  Stitched: {stitched_path}")
    print()

    # ── Step 1+2: Stitch ──────────────────────────────────────────────────────
    if args.skip_stitch:
        if not stitched_path.is_file():
            sys.exit(
                f"ERROR: --skip-stitch given but no stitched image at {stitched_path}.\n"
                f"       Provide --stitched-image <path> pointing to an existing file."
            )
        print(f"Skipping stitch. Using existing image: {stitched_path}")
    else:
        print("─" * 60)
        print("STEP 1/2 — Stitching image patches")
        print("─" * 60)
        image_folder = find_image_folder(dataset_dir)
        stitch_patches(
            image_folder=image_folder,
            output_path=stitched_path,
            grid=args.grid,
        )

    # ── Step 3+4: Load model + VQA ────────────────────────────────────────────
    print()
    print("─" * 60)
    print("STEP 2/2 — Visual question answering")
    print("─" * 60)
    run_vqa(
        stitched_image=stitched_path,
        test_csv=test_csv,
        output_csv=output_csv,
    )

    print()
    print("=" * 60)
    print(f"  DONE  →  {output_csv}")
    print("=" * 60)


if __name__ == "__main__":
    main()