from __future__ import annotations

import argparse
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path


DEFAULT_REFERENCE_DIR = (
    Path(__file__).parent / "Data" / "DISARM++ preprocessed"
)
SAMPLE_ID_PATTERN = re.compile(
    r"(ADNI2_(?:GE|Philips|Siemens)_.+?_T1W_V1)",
    re.IGNORECASE,
)
NIFTI_EXTENSIONS = (".nii", ".nii.gz")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Copy preprocessed NIfTI files into the existing ADNI2 "
            "train/test and site assignments."
        )
    )
    parser.add_argument(
        "source_dir",
        type=Path,
        help="directory containing preprocessed NIfTI files",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="new, empty directory for the split files",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=DEFAULT_REFERENCE_DIR,
        help=f"directory containing the reference train/test split (default: {DEFAULT_REFERENCE_DIR})",
    )
    args = parser.parse_args()

    source_dir = args.source_dir.resolve()
    output_dir = args.output_dir.resolve()
    reference_dir = args.reference_dir.resolve()

    if not source_dir.is_dir():
        parser.error(f"not a source directory: {source_dir}")
    if not reference_dir.is_dir():
        parser.error(f"not a reference directory: {reference_dir}")
    if _is_within(source_dir, output_dir) or _is_within(output_dir, source_dir):
        parser.error("source and output directories must not contain one another")
    if _is_within(reference_dir, output_dir) or _is_within(output_dir, reference_dir):
        parser.error(
            "reference and output directories must not contain one another"
        )
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(
            f"output directory is not empty: {output_dir}; "
            "choose an empty directory to avoid mixing split files"
        )

    assignments = _read_assignments(reference_dir, parser)
    source_files = _read_source_files(source_dir, parser)
    planned: list[tuple[Path, Path, str]] = []
    seen_destinations: set[Path] = set()
    present_ids: set[str] = set()
    source_by_id: dict[str, Path] = {}

    for source in source_files:
        sample_id = _sample_id(source.name)
        if sample_id is None:
            parser.error(f"cannot identify a dataset sample in filename: {source}")
        if sample_id in source_by_id:
            parser.error(
                f"duplicate source sample {sample_id}: "
                f"{source_by_id[sample_id]} and {source}"
            )
        if sample_id not in assignments:
            parser.error(
                f"sample is not present in the reference split: "
                f"{source.name} ({sample_id})"
            )

        source_by_id[sample_id] = source
        split, site = assignments[sample_id]
        destination = output_dir / split / site / source.name
        if destination in seen_destinations:
            parser.error(f"multiple source files would overwrite: {destination}")
        seen_destinations.add(destination)
        present_ids.add(sample_id)
        planned.append((source, destination, sample_id))

    if not planned:
        parser.error(f"no NIfTI files found in {source_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for source, destination, _ in planned:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    counts: dict[tuple[str, str], int] = defaultdict(int)
    for sample_id in present_ids:
        split, site = assignments[sample_id]
        counts[(split, site)] += 1

    missing_ids = sorted(set(assignments) - present_ids)
    print(
        f"Copied {len(planned)} file(s) for {len(present_ids)} sample(s) "
        f"to {output_dir}"
    )
    print(f"{'Split':<8}{'Site':<20}{'Samples':>10}")
    for (split, site), count in sorted(counts.items()):
        print(f"{split:<8}{site:<20}{count:>10}")
    if missing_ids:
        print(
            f"\nNote: {len(missing_ids)} reference sample(s) were not found "
            "in the source directory:",
            file=sys.stderr,
        )
        for sample_id in missing_ids:
            print(f"  {sample_id}", file=sys.stderr)


def _read_assignments(
    reference_dir: Path, parser: argparse.ArgumentParser
) -> dict[str, tuple[str, str]]:
    assignments: dict[str, tuple[str, str]] = {}
    for path in sorted(reference_dir.rglob("*")):
        if not path.is_file() or not _is_nifti(path):
            continue

        relative = path.relative_to(reference_dir)
        if len(relative.parts) < 3 or relative.parts[0] not in ("train", "test"):
            parser.error(
                f"reference file must be under train/<site> or test/<site>: {path}"
            )
        sample_id = _sample_id(path.name)
        if sample_id is None:
            parser.error(f"cannot identify a dataset sample in reference: {path}")
        assignment = (relative.parts[0], relative.parts[1])
        if sample_id in assignments:
            parser.error(
                f"duplicate sample in reference split: {sample_id}; "
                "each sample must have exactly one train/test assignment"
            )
        assignments[sample_id] = assignment

    if not assignments:
        parser.error(f"no reference NIfTI files found in {reference_dir}")
    return assignments


def _read_source_files(
    source_dir: Path, parser: argparse.ArgumentParser
) -> list[Path]:
    files = sorted(
        path
        for path in source_dir.rglob("*")
        if path.is_file() and _is_nifti(path)
    )
    if not files:
        parser.error(f"no NIfTI files found in {source_dir}")
    return files


def _sample_id(filename: str) -> str | None:
    stem = filename
    for extension in NIFTI_EXTENSIONS:
        if stem.lower().endswith(extension):
            stem = stem[: -len(extension)]
            break
    match = SAMPLE_ID_PATTERN.search(stem)
    return match.group(1).upper() if match else None


def _is_nifti(path: Path) -> bool:
    return path.name.lower().endswith(NIFTI_EXTENSIONS)


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    main()
