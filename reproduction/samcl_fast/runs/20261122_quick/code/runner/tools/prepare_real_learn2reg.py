#!/usr/bin/env python
"""Prepare the four real Learn2Reg tasks for the Continual-Reg providers.

The source archives use the official ``imagesTr``/``labelsTr`` layout.  The
Continual-Reg providers expect task/split/kind directories and assume that the
volumes have already been resampled.  This tool reconstructs the split used by
the paper from the provider documentation and the released case numbering,
resamples without modifying the staged inputs, and writes a provenance map.

All output files are written through a sibling ``.partial`` file and renamed
only after they can be opened and validated.  ``--resume`` may therefore be
used after a killed job without trusting incomplete files.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to


TARGET_SPACING = {
    "OASIS": (2.0, 2.0, 2.0),
    "AbdomenCTCT": (3.0, 3.0, 3.0),
    "NLST": (3.0, 3.0, 3.0),
    "AbdomenMRCT": (3.0, 3.0, 3.0),
}

EXPECTED_IMAGE_COUNTS = {
    "OASIS": {"train": 290, "valid": 40, "test": 84},
    "AbdomenCTCT": {"train": 21, "valid": 3, "test": 6},
    # NLST counts are pairs; each pair contains two images.
    "NLST": {"train": 294, "valid": 42, "test": 84},
    "AbdomenMRCT": {"train": 80, "valid": 9, "test": 16},
}

SOURCE_ROOTS = {
    "OASIS": Path("OASIS/OASIS"),
    "AbdomenCTCT": Path("AbdomenCTCT/AbdomenCTCT"),
    "NLST": Path("NLST2023/NLST"),
    "AbdomenMRCT": Path("AbdomenMRCT/AbdomenMRCT"),
}

COMPANIONS = {
    "OASIS": (("labelsTr", "labels", "label"), ("masksTr", "masks", "mask")),
    "AbdomenCTCT": (("labelsTr", "labels", "label"),),
    "NLST": (("masksTr", "masks", "mask"), ("keypointsTr", "keypoints", "keypoint")),
    "AbdomenMRCT": (("labelsTr", "labels", "label"), ("masksTr", "masks", "mask")),
}

SPLIT_STATUS = "author_split_reconstructed_from_provider_case_boundaries"


@dataclass(frozen=True)
class Asset:
    task: str
    split: str
    case_id: str
    image_id: str
    modality: str
    kind: str
    source: str
    destination: str


def _stem(path: Path) -> str:
    if path.name.endswith(".nii.gz"):
        return path.name[:-7]
    return path.stem


def _identity(path: Path) -> Tuple[str, str, str]:
    image_id = _stem(path)
    case_id, modality = image_id.rsplit("_", 1)
    return case_id, image_id, modality


def _sequential_splits(paths: Sequence[Path], counts: Sequence[int]) -> Dict[str, str]:
    if len(paths) != sum(counts):
        raise ValueError(f"Expected {sum(counts)} files, found {len(paths)}")
    result: Dict[str, str] = {}
    offset = 0
    for split, count in zip(("train", "valid", "test"), counts):
        for path in paths[offset:offset + count]:
            result[path.name] = split
        offset += count
    return result


def _nlst_splits(image_dir: Path) -> Dict[str, str]:
    paths = sorted(image_dir.glob("*.nii.gz"))
    groups: Dict[str, List[Path]] = {}
    for path in paths:
        case_id, _, _ = _identity(path)
        groups.setdefault(case_id, []).append(path)
    ordered = sorted(groups.items())
    if len(ordered) != 210 or any(len(items) != 2 for _, items in ordered):
        raise ValueError(f"NLST requires 210 complete pairs, got {len(ordered)} groups")
    # These boundaries are also documented by the provider example: valid
    # begins at NLST_0237.  The released IDs contain 0001-0110 and 0200-0299.
    result: Dict[str, str] = {}
    offset = 0
    for split, count in zip(("train", "valid", "test"), (147, 21, 42)):
        for _, items in ordered[offset:offset + count]:
            for path in items:
                result[path.name] = split
        offset += count
    boundaries = {
        "train": (ordered[0][0], ordered[146][0]),
        "valid": (ordered[147][0], ordered[167][0]),
        "test": (ordered[168][0], ordered[209][0]),
    }
    expected = {
        "train": ("NLST_0001", "NLST_0236"),
        "valid": ("NLST_0237", "NLST_0257"),
        "test": ("NLST_0258", "NLST_0299"),
    }
    if boundaries != expected:
        raise ValueError(f"Unexpected NLST boundaries: {boundaries}")
    return result


def _mrct_splits(image_dir: Path) -> Dict[str, str]:
    paths = sorted(image_dir.glob("*.nii.gz"))
    by_case: Dict[str, Dict[str, Path]] = {}
    for path in paths:
        case_id, _, modality = _identity(path)
        by_case.setdefault(case_id, {})[modality] = path

    result: Dict[str, str] = {}
    paired = sorted(case for case, mods in by_case.items() if set(mods) == {"0000", "0001"})
    if paired != [f"AbdomenMRCT_{index:04d}" for index in range(1, 9)]:
        raise ValueError(f"Unexpected paired MRCT test cases: {paired}")
    for case in paired:
        for path in by_case[case].values():
            result[path.name] = "test"

    for case, modalities in sorted(by_case.items()):
        if case in paired:
            continue
        if len(modalities) != 1:
            raise ValueError(f"Unexpected MRCT modalities for {case}: {sorted(modalities)}")
        modality, path = next(iter(modalities.items()))
        number = int(case.rsplit("_", 1)[1])
        if modality == "0000":
            split = "train" if 1051 <= number <= 1086 else "valid" if 1087 <= number <= 1090 else None
        else:
            split = "train" if 1001 <= number <= 1045 else "valid" if 1046 <= number <= 1050 else None
        if split is None:
            raise ValueError(f"Unexpected unpaired MRCT image: {path.name}")
        result[path.name] = split

    counts = {split: sum(value == split for value in result.values()) for split in ("train", "valid", "test")}
    if counts != EXPECTED_IMAGE_COUNTS["AbdomenMRCT"]:
        raise ValueError(f"Unexpected MRCT split counts: {counts}")
    return result


def build_assets(staging_root: Path, output_root: Path) -> List[Asset]:
    assets: List[Asset] = []
    for task, relative_root in SOURCE_ROOTS.items():
        source_root = staging_root / relative_root
        image_dir = source_root / "imagesTr"
        images = sorted(image_dir.glob("*.nii.gz"))
        if task == "OASIS":
            split_map = _sequential_splits(images, (290, 40, 84))
        elif task == "AbdomenCTCT":
            split_map = _sequential_splits(images, (21, 3, 6))
        elif task == "NLST":
            split_map = _nlst_splits(image_dir)
        elif task == "AbdomenMRCT":
            split_map = _mrct_splits(image_dir)
        else:  # pragma: no cover
            raise KeyError(task)

        counts = {split: sum(value == split for value in split_map.values()) for split in ("train", "valid", "test")}
        if counts != EXPECTED_IMAGE_COUNTS[task]:
            raise ValueError(f"Unexpected {task} split counts: {counts}")

        for image in images:
            split = split_map[image.name]
            case_id, image_id, modality = _identity(image)
            destination = output_root / task / split / "images" / image.name
            assets.append(Asset(task, split, case_id, image_id, modality, "image", str(image), str(destination)))
            for source_dir, destination_dir, kind in COMPANIONS[task]:
                suffix = ".csv" if kind == "keypoint" else ".nii.gz"
                companion_name = image_id + suffix
                source = source_root / source_dir / companion_name
                if not source.is_file():
                    raise FileNotFoundError(source)
                destination = output_root / task / split / destination_dir / companion_name
                assets.append(Asset(task, split, case_id, image_id, modality, kind, str(source), str(destination)))
    return assets


def _target_geometry(image: nib.spatialimages.SpatialImage, spacing: Sequence[float]) -> Tuple[Tuple[int, int, int], np.ndarray]:
    source_shape = np.asarray(image.shape[:3], dtype=np.int64)
    source_spacing = np.asarray(image.header.get_zooms()[:3], dtype=np.float64)
    target_spacing = np.asarray(spacing, dtype=np.float64)
    target_shape = np.rint(source_shape * source_spacing / target_spacing).astype(np.int64)
    if np.any(target_shape < 1):
        raise ValueError(f"Invalid target shape {target_shape}")

    affine = np.asarray(image.affine, dtype=np.float64)
    directions = affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0, keepdims=True)
    target_affine = np.eye(4, dtype=np.float64)
    target_affine[:3, :3] = directions * target_spacing
    source_center = nib.affines.apply_affine(affine, (source_shape - 1) / 2.0)
    target_affine[:3, 3] = source_center - target_affine[:3, :3] @ ((target_shape - 1) / 2.0)
    return tuple(int(value) for value in target_shape), target_affine


def _partial_path(destination: Path) -> Path:
    if destination.name.endswith(".nii.gz"):
        return destination.with_name(destination.name[:-7] + ".partial.nii.gz")
    return destination.with_name(destination.name + ".partial")


def _validate_existing(asset: Asset) -> bool:
    destination = Path(asset.destination)
    if not destination.is_file():
        return False
    source_image = nib.load(asset.source if asset.kind != "keypoint" else asset.source.replace("keypointsTr", "imagesTr").replace(".csv", ".nii.gz"))
    expected_shape, _ = _target_geometry(source_image, TARGET_SPACING[asset.task])
    if asset.kind == "keypoint":
        points = np.loadtxt(destination, delimiter=",", ndmin=2)
        return (points.ndim == 2 and points.shape[1] == 3 and np.isfinite(points).all()
                and np.all(points >= -1e-6) and np.all(points <= np.asarray(expected_shape) - 1 + 1e-6))
    image = nib.load(str(destination))
    spacing = np.asarray(image.header.get_zooms()[:3])
    return tuple(image.shape[:3]) == expected_shape and np.allclose(spacing, TARGET_SPACING[asset.task], atol=1e-5)


def _write_nifti(asset: Asset) -> Dict[str, object]:
    source = Path(asset.source)
    destination = Path(asset.destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image = nib.load(str(source))
    target_shape, target_affine = _target_geometry(image, TARGET_SPACING[asset.task])
    order = 1 if asset.kind == "image" else 0
    resampled = resample_from_to(image, (target_shape, target_affine), order=order, mode="constant", cval=0.0)
    data = np.asarray(resampled.dataobj)
    if asset.kind == "image":
        data = data.astype(np.float32, copy=False)
    elif asset.kind == "mask":
        data = (data > 0.5).astype(np.uint8, copy=False)
    else:
        source_dtype = np.dtype(image.get_data_dtype())
        if not np.issubdtype(source_dtype, np.integer):
            source_dtype = np.dtype(np.int16)
        data = np.rint(data).astype(source_dtype, copy=False)
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite output for {source}")

    header = image.header.copy()
    output = nib.Nifti1Image(data, target_affine, header=header)
    output.set_data_dtype(data.dtype)
    output.set_qform(target_affine, code=1)
    output.set_sform(target_affine, code=1)
    partial = _partial_path(destination)
    if partial.exists():
        partial.unlink()
    nib.save(output, str(partial))
    check = nib.load(str(partial))
    if tuple(check.shape[:3]) != target_shape:
        raise ValueError(f"Bad written shape for {destination}: {check.shape}")
    if not np.allclose(check.header.get_zooms()[:3], TARGET_SPACING[asset.task], atol=1e-5):
        raise ValueError(f"Bad written spacing for {destination}: {check.header.get_zooms()[:3]}")
    os.replace(partial, destination)
    return {
        **asdict(asset),
        "source_shape": "x".join(map(str, image.shape[:3])),
        "source_spacing": "x".join(f"{value:.6g}" for value in image.header.get_zooms()[:3]),
        "output_shape": "x".join(map(str, target_shape)),
        "output_spacing": "x".join(f"{value:.6g}" for value in TARGET_SPACING[asset.task]),
        "orientation": "".join(nib.aff2axcodes(target_affine)),
        "dtype": str(data.dtype),
        "min": float(data.min()),
        "max": float(data.max()),
        "finite": True,
        "nonzero_ratio": float(np.count_nonzero(data) / data.size),
        "split_status": SPLIT_STATUS,
        "interpolation": "linear" if order == 1 else "nearest",
        "boundary_clipped_points": "",
        "max_boundary_clip_vox": "",
    }


def _write_keypoints(asset: Asset) -> Dict[str, object]:
    source = Path(asset.source)
    destination = Path(asset.destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_image_path = Path(str(source).replace("keypointsTr", "imagesTr").replace(".csv", ".nii.gz"))
    source_image = nib.load(str(source_image_path))
    target_shape, target_affine = _target_geometry(source_image, TARGET_SPACING[asset.task])
    points = np.loadtxt(source, delimiter=",", ndmin=2).astype(np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError(f"Invalid keypoints {source}: {points.shape}")
    world = nib.affines.apply_affine(source_image.affine, points)
    transformed = nib.affines.apply_affine(np.linalg.inv(target_affine), world).astype(np.float32)
    upper = np.asarray(target_shape, dtype=np.float32) - 1
    clipped = np.clip(transformed, 0, upper)
    adjustment = np.abs(clipped - transformed)
    max_adjustment = float(adjustment.max())
    if max_adjustment > 0.251:
        raise ValueError(f"Keypoints exceed the allowed half-grid boundary tolerance: {source} ({max_adjustment})")
    clipped_points = int(np.count_nonzero(np.any(adjustment > 0, axis=1)))
    transformed = clipped
    partial = _partial_path(destination)
    if partial.exists():
        partial.unlink()
    np.savetxt(partial, transformed, delimiter=",", fmt="%.6f")
    check = np.loadtxt(partial, delimiter=",", ndmin=2)
    if check.shape != transformed.shape or not np.isfinite(check).all():
        raise ValueError(f"Bad written keypoints for {destination}")
    os.replace(partial, destination)
    return {
        **asdict(asset),
        "source_shape": "x".join(map(str, source_image.shape[:3])),
        "source_spacing": "x".join(f"{value:.6g}" for value in source_image.header.get_zooms()[:3]),
        "output_shape": "x".join(map(str, target_shape)),
        "output_spacing": "x".join(f"{value:.6g}" for value in TARGET_SPACING[asset.task]),
        "orientation": "".join(nib.aff2axcodes(target_affine)),
        "dtype": "float32",
        "min": float(transformed.min()),
        "max": float(transformed.max()),
        "finite": True,
        "nonzero_ratio": "",
        "split_status": SPLIT_STATUS,
        "interpolation": "affine_voxel_to_world_to_voxel",
        "boundary_clipped_points": clipped_points,
        "max_boundary_clip_vox": max_adjustment,
    }


def process_asset(asset: Asset) -> Dict[str, object]:
    return _write_keypoints(asset) if asset.kind == "keypoint" else _write_nifti(asset)


def _atomic_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    fieldnames = list(rows[0]) if rows else ["task"]
    with partial.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(partial, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--staging-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--reports-dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    assets = build_assets(args.staging_root.resolve(), args.output_root.resolve())
    plan_counts: Dict[str, Dict[str, int]] = {}
    for asset in assets:
        if asset.kind != "image":
            continue
        plan_counts.setdefault(asset.task, {}).setdefault(asset.split, 0)
        plan_counts[asset.task][asset.split] += 1
    plan = {
        "split_status": SPLIT_STATUS,
        "target_spacing": TARGET_SPACING,
        "image_counts": plan_counts,
        "asset_count": len(assets),
        "output_root": str(args.output_root.resolve()),
    }
    print(json.dumps(plan, indent=2, sort_keys=True), flush=True)
    if args.plan_only:
        return

    args.output_root.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, object]] = []
    pending: List[Asset] = []
    for asset in assets:
        destination = Path(asset.destination)
        if destination.exists():
            if not args.resume:
                raise FileExistsError(f"Refusing existing output without --resume: {destination}")
            if not _validate_existing(asset):
                raise ValueError(f"Existing output failed resume validation: {destination}")
            # Reprocessing a valid file would waste I/O; its detailed row is
            # reconstructed by a cheap validation pass at the end if needed.
            continue
        pending.append(asset)

    print(f"assets_total={len(assets)} pending={len(pending)} workers={args.workers}", flush=True)
    completed = 0
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(process_asset, asset): asset for asset in pending}
        for future in as_completed(futures):
            rows.append(future.result())
            completed += 1
            if completed == 1 or completed % 25 == 0 or completed == len(pending):
                print(f"completed={completed}/{len(pending)}", flush=True)

    # A resumed run may not have rows for skipped files.  Validate the entire
    # tree and reconstruct lightweight rows so the provenance map is complete.
    by_destination = {row["destination"]: row for row in rows}
    for asset in assets:
        if asset.destination in by_destination:
            continue
        if not _validate_existing(asset):
            raise ValueError(f"Missing or invalid final output: {asset.destination}")
        if asset.kind == "keypoint":
            row = _write_keypoints(asset)
        else:
            image = nib.load(asset.destination)
            data = np.asarray(image.dataobj)
            row = {
                **asdict(asset),
                "source_shape": "",
                "source_spacing": "",
                "output_shape": "x".join(map(str, image.shape[:3])),
                "output_spacing": "x".join(f"{value:.6g}" for value in image.header.get_zooms()[:3]),
                "orientation": "".join(nib.aff2axcodes(image.affine)),
                "dtype": str(data.dtype),
                "min": float(data.min()),
                "max": float(data.max()),
                "finite": bool(np.isfinite(data).all()),
                "nonzero_ratio": float(np.count_nonzero(data) / data.size),
                "split_status": SPLIT_STATUS,
                "interpolation": "resume_validated",
                "boundary_clipped_points": "",
                "max_boundary_clip_vox": "",
            }
        by_destination[asset.destination] = row

    ordered_rows = [by_destination[asset.destination] for asset in assets]
    _atomic_csv(args.reports_dir / "source_to_processed.csv", ordered_rows)
    plan_path = args.reports_dir / "preprocessing_plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    partial = plan_path.with_name(plan_path.name + ".partial")
    partial.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    os.replace(partial, plan_path)
    marker = args.output_root / ".preprocessing_complete.json"
    marker_partial = marker.with_name(marker.name + ".partial")
    marker_partial.write_text(json.dumps({**plan, "status": "complete"}, indent=2, sort_keys=True) + "\n")
    os.replace(marker_partial, marker)
    print(f"PREPROCESSING_COMPLETE output={args.output_root} reports={args.reports_dir}", flush=True)


if __name__ == "__main__":
    main()
