#!/usr/bin/env python3
"""
Extract artery and vein annotations from UWF (Ultra-Wide Field) vessel images.

Annotations are blue paint strokes. This script extracts them into binary
masks (white=annotation, black=background).

Three dataset formats are handled:

  DR / BRVO — Blue annotation on original UWF image (RGB):
    Case 1 (most): Color UWF original — blue channel is near zero.
                   Annotation: B > threshold.
    Case 2 (few):  Grayscale original — all channels equal in background.
                   Annotation: B - max(R,G) > threshold.

  CRVO — Blue annotation on transparent background (RGBA):
    Annotation: alpha channel > 0.

Source filenames may contain _red, _green, _clahe suffixes — these are
stripped in the output label filename (e.g. 1598od_green_clahe_a.png →
1598od_a.png).

Output: binary mask images (mode 'L', 0=background, 255=annotation) saved to
        data/label/DR/, data/label/BRVO/, data/label/CRVO/, flat structure.
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image
from pathlib import Path

# ---------------------------------------------------------------------------
# Thresholds (tuned from pixel-level analysis of the dataset)
# ---------------------------------------------------------------------------
CASE_DETECT_RG_DIFF = 5.0    # mean|R-G| below this → grayscale original
CASE1_BLUE_THRESH = 100      # B > this → annotation (color original)
CASE2_DIFF_THRESH = 20       # B - max(R,G) > this → annotation (grayscale)

# Suffixes to strip from output filenames
STRIP_SUFFIXES = ('_clahe', '_green', '_red')


def is_grayscale_original(img: np.ndarray) -> bool:
    """
    Return True if the source image is grayscale-based (Case 2).

    In grayscale originals the red and green channels are nearly identical
    everywhere. In color UWF originals they differ substantially because the
    retina is imaged in red/green wavelengths.
    """
    r = img[:, :, 0].astype(np.float64)
    g = img[:, :, 1].astype(np.float64)
    mean_abs_diff = np.abs(r - g).mean()
    return mean_abs_diff < CASE_DETECT_RG_DIFF


def extract_mask(img: np.ndarray, is_gray: bool) -> np.ndarray:
    """
    Extract the blue annotation as a binary mask (RGB images).

    Parameters
    ----------
    img : np.ndarray
        Source image array (H, W, C), C >= 3.
    is_gray : bool
        True for grayscale-original images, False for color UWF originals.

    Returns
    -------
    np.ndarray (dtype=uint8)
        Binary mask, 255 where annotation exists, 0 elsewhere.
    """
    r = img[:, :, 0].astype(np.float64)
    g = img[:, :, 1].astype(np.float64)
    b = img[:, :, 2].astype(np.float64)

    if is_gray:
        # Case 2 — grayscale original with blue overlay.
        # Background: R ≈ G ≈ B.  Annotation: B ≫ R,G.
        mask = b - np.maximum(r, g) > CASE2_DIFF_THRESH
    else:
        # Case 1 — colour UWF original (near-zero blue channel).
        # Any pixel with a substantial blue value is annotation.
        mask = b > CASE1_BLUE_THRESH

    return (mask * 255).astype(np.uint8)


def extract_mask_rgba(img: np.ndarray) -> np.ndarray:
    """
    Extract annotation from an RGBA image using the alpha channel.

    CRVO images have blue annotation on a transparent background.
    The alpha channel directly marks annotation pixels.

    Parameters
    ----------
    img : np.ndarray
        RGBA image array (H, W, 4).

    Returns
    -------
    np.ndarray (dtype=uint8)
        Binary mask, 255 where annotation exists, 0 elsewhere.
    """
    alpha = img[:, :, 3]
    mask = alpha > 0
    return (mask * 255).astype(np.uint8)


def classify_vessel_type(filename: str) -> str:
    """
    Determine whether a file is an artery ('a') or vein ('v') annotation.

    In BRVO_vessel the suffix _a / _v before .png encodes the type.
    In DR_vessel files we also check the filename for _a / _v.
    Falls back to the parent directory name if the filename is ambiguous.
    """
    stem = Path(filename).stem  # removes last .png only
    # Handle double-extension like ".png.png"
    if stem.endswith('.png'):
        stem = stem[:-4]

    if stem.endswith('_a'):
        return 'a'
    elif stem.endswith('_v'):
        return 'v'
    return None  # caller should fall back to directory


def clean_stem(stem: str) -> str:
    """
    Remove _red, _green, _clahe suffixes from a filename stem.

    Example: '1598od_green_clahe' → '1598od'
    """
    for suffix in STRIP_SUFFIXES:
        stem = stem.replace(suffix, '')
    return stem


def build_output_name(src_filename: str, vessel_type: str) -> str:
    """
    Build a clean output filename from the source filename.

    Strips _red/_green/_clahe suffixes and ensures the result ends with
    _a.png or _v.png.

    Example:
        1598od_green_clahe_a.png → 1598od_a.png
        1558od_clahe_a.png.png   → 1558od_a.png
        2516od_clahe_a(1).png    → 2516od(1)_a.png
        20170123..._a.png        → 20170123..._a.png  (no change)
    """
    stem = Path(src_filename).stem  # strips .png
    # Handle double-extension like ".png.png"
    if stem.endswith('.png'):
        stem = Path(stem).stem

    # Strip _red, _green, _clahe
    stem = clean_stem(stem)

    # Remove any lingering _a or _v (handles edge cases like xxx_a(1))
    stem = stem.replace('_a', '').replace('_v', '')

    return f'{stem}_{vessel_type}.png'


def process_file(
    src_path: str,
    dst_dir: str,
    vessel_type: str,
    dry_run: bool = False,
) -> tuple:
    """
    Process a single image file.

    Returns (status, message) where status is 'ok', 'skip', or 'error'.
    """
    try:
        pil_img = Image.open(src_path)
        img = np.array(pil_img)
    except Exception as e:
        return ('error', f'Cannot open: {e}')

    if img.ndim < 2:
        return ('error', f'Expected >=2D image, got shape {img.shape}')

    # Detect format and extract
    is_rgba = (img.ndim == 3 and img.shape[2] == 4)
    is_rgb = (img.ndim == 3 and img.shape[2] >= 3)

    if is_rgba:
        # Check if alpha channel actually indicates transparency (CRVO)
        # or is just a fully opaque RGBA encoding of an RGB image (DR/BRVO).
        # Some DR green-channel images have a few edge pixels with A=0,
        # so we require >1% of pixels to be transparent to qualify as CRVO.
        alpha = img[:, :, 3]
        transparent_ratio = (alpha < 255).sum() / alpha.size
        has_transparency = transparent_ratio > 0.01

    if is_rgba and has_transparency:
        # CRVO: transparent background with blue annotation
        case_label = 'rgba'
        mask = extract_mask_rgba(img)
    elif is_rgb or is_rgba:
        # DR / BRVO: annotation on original UWF image
        # (also handles RGBA images with fully opaque alpha)
        rgb = img[:, :, :3] if is_rgba else img
        is_gray = is_grayscale_original(rgb)
        case_label = 'gray' if is_gray else 'color'
        mask = extract_mask(rgb, is_gray)
    else:
        return ('error', f'Unexpected image shape {img.shape}')

    anno_pixels = (mask > 0).sum()
    total_pixels = mask.size
    ratio = 100.0 * anno_pixels / total_pixels if total_pixels > 0 else 0

    # Build clean output filename
    out_name = build_output_name(Path(src_path).name, vessel_type)
    out_path = os.path.join(dst_dir, out_name)

    if not dry_run:
        os.makedirs(dst_dir, exist_ok=True)
        Image.fromarray(mask, mode='L').save(out_path)

    return ('ok', f'{case_label} | {anno_pixels:>8d} px ({ratio:5.1f}%) → {out_path}')


def collect_files(data_dir: str):
    """
    Collect (src_path, vessel_type) pairs from the data directory tree.

    For DR_vessel: files come from a/ and v/ subdirectories.
    For BRVO_vessel: files are mixed; vessel type is inferred from filename.
    """
    pairs = []

    for root, dirs, files in os.walk(data_dir):
        for fname in files:
            if not fname.lower().endswith('.png'):
                continue

            src_path = os.path.join(root, fname)
            rel = os.path.relpath(src_path, data_dir)

            # Try filename-based classification first
            vtype = classify_vessel_type(fname)

            if vtype is None:
                # Fall back to parent directory name
                parent = os.path.basename(os.path.dirname(src_path))
                if parent in ('a', 'v'):
                    vtype = parent
                else:
                    # Last resort: check directory path components
                    parts = rel.replace('\\', '/').split('/')
                    for p in parts:
                        if p in ('a', 'v'):
                            vtype = p
                            break

            if vtype not in ('a', 'v'):
                print(f'  WARNING: cannot determine vessel type for {src_path}, skipping')
                continue

            pairs.append((src_path, vtype))

    return pairs


def main():
    parser = argparse.ArgumentParser(
        description='Extract artery/vein annotations from UWF vessel images.'
    )
    parser.add_argument(
        '--data-dir', default='data',
        help='Root data directory (default: data)'
    )
    parser.add_argument(
        '--dry-run', action='store_true',
        help='Analyze only, do not write output files'
    )
    parser.add_argument(
        '--quiet', action='store_true',
        help='Suppress per-file output'
    )
    args = parser.parse_args()

    base = Path(args.data_dir)

    # ---- Source directories -------------------------------------------------
    src_sets = {
        'DR': os.path.join(base, 'DR_vessel'),
        'BRVO': os.path.join(base, 'BRVO_vessel'),
        'CRVO': os.path.join(base, 'CRVO_vessel'),
    }

    # ---- Output directories (fixed under data/label/, flat) -----------------
    dst_sets = {
        'DR': os.path.join('data', 'label', 'DR'),
        'BRVO': os.path.join('data', 'label', 'BRVO'),
        'CRVO': os.path.join('data', 'label', 'CRVO'),
    }

    stats = {'ok': 0, 'error': 0, 'skip': 0, 'color': 0, 'gray': 0, 'rgba': 0}

    for dataset_name, src_dir in src_sets.items():
        if not os.path.isdir(src_dir):
            print(f'[SKIP] {src_dir} not found')
            continue

        print(f'\n{"="*60}')
        print(f'Processing {dataset_name} ({src_dir})')
        print(f'{"="*60}')

        files = collect_files(src_dir)
        files.sort(key=lambda x: x[0])

        if not files:
            print('  No PNG files found.')
            continue

        for src_path, vtype in files:
            status, msg = process_file(
                src_path,
                dst_sets[dataset_name],
                vtype,
                dry_run=args.dry_run,
            )

            if status == 'ok':
                stats['ok'] += 1
                if 'rgba' in msg:
                    stats['rgba'] += 1
                elif 'gray' in msg:
                    stats['gray'] += 1
                else:
                    stats['color'] += 1
            elif status == 'error':
                stats['error'] += 1
            else:
                stats['skip'] += 1

            if not args.quiet:
                tag = {'ok': '  ✓', 'error': '  ✗', 'skip': '  -'}[status]
                print(f'{tag} {msg}')

    # ---- Summary ------------------------------------------------------------
    print(f'\n{"="*60}')
    print('Summary')
    print(f'{"="*60}')
    print(f'  Total processed:  {stats["ok"]}')
    print(f'    Color UWF:      {stats["color"]}  (Case 1, B > {CASE1_BLUE_THRESH})')
    print(f'    Grayscale:      {stats["gray"]}   (Case 2, B-max(R,G) > {CASE2_DIFF_THRESH})')
    print(f'    RGBA (CRVO):    {stats["rgba"]}   (alpha > 0)')
    print(f'  Errors:           {stats["error"]}')
    print(f'  Skipped:          {stats["skip"]}')
    if args.dry_run:
        print('\n  (dry-run — no files written)')
    else:
        print(f'\n  Output directories:')
        for ds, d in dst_sets.items():
            if os.path.isdir(d):
                count = len([f for f in os.listdir(d) if f.endswith('.png')])
                print(f'    {d}  ({count} files)')


if __name__ == '__main__':
    main()
