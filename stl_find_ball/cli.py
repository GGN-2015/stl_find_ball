"""Detect spheres in an STL model or inspect a saved sphere list."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys

from .ball_center import locate_sphere_in_stl, vtk_visualization

try:
    _VERSION = version("stl-find-ball")
except PackageNotFoundError:
    # This fallback keeps ``python -m stl_find_ball.cli`` useful from a checkout.
    _VERSION = "0.1.4"


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def _neighborhood_size(value: str) -> int:
    parsed = _positive_int(value)
    if parsed < 4:
        raise argparse.ArgumentTypeError("must be at least 4")
    return parsed


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be a finite number greater than 0")
    return parsed


def _distance_tolerance(value: str) -> float:
    parsed = _positive_float(value)
    if parsed >= 1:
        raise argparse.ArgumentTypeError("must be less than 1")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stl-find-ball",
        description="Find spherical structures in an STL model and save them as JSON.",
        epilog="To inspect saved spheres in VTK, run %(prog)s check STL_PATH BLIST_PATH.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_VERSION}",
    )
    parser.add_argument("stl_path", type=Path, help="path to the input STL file")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="JSON output path (default: input filename with a .blist extension)",
    )
    parser.add_argument(
        "--k",
        type=_neighborhood_size,
        default=20,
        metavar="N",
        help="number of neighbors used to smooth surface normals (default: 20, minimum: 4)",
    )
    parser.add_argument(
        "--dist-tol-ratio",
        type=_distance_tolerance,
        default=0.05,
        metavar="RATIO",
        help="relative shell-distance tolerance, between 0 and 1 (default: 0.05)",
    )
    parser.add_argument(
        "--merge-ball-tol-ratio",
        type=_positive_float,
        default=0.2,
        metavar="RATIO",
        help="maximum relative center distance for merging spheres (default: 0.2)",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=_positive_int,
        default=15,
        metavar="N",
        help="minimum number of supporting shell vertices (default: 15)",
    )
    parser.add_argument(
        "--max-ball-size",
        type=_positive_float,
        default=10.0,
        metavar="RADIUS",
        help="maximum candidate sphere radius (default: 10.0)",
    )
    parser.add_argument(
        "--min-ball-size",
        type=_positive_float,
        default=1.0,
        metavar="RADIUS",
        help="minimum candidate sphere radius (default: 1.0)",
    )
    parser.add_argument(
        "--max-sample-points",
        type=_nonnegative_int,
        default=200_000,
        metavar="N",
        help="maximum vertices used for center voting (default: 200000, 0 uses all vertices)",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=4096,
        metavar="N",
        help="number of vertices per normal-smoothing batch (default: 4096)",
    )
    parser.add_argument(
        "--max-ball-count",
        type=_positive_int,
        default=8,
        metavar="N",
        help="maximum number of spheres in the result (default: 8)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="open an interactive VTK window after detection",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="suppress detection and visualization progress output",
    )
    return parser


def _read_blist(path: Path) -> list[tuple[tuple[float, float, float], float]]:
    with path.open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if not isinstance(data, list):
        raise ValueError("expected a JSON array of spheres")

    spheres = []
    for index, item in enumerate(data, start=1):
        match item:
            case [[x, y, z], radius] if all(
                type(n) in (int, float) and math.isfinite(n) for n in (x, y, z, radius)
            ) and radius > 0:
                spheres.append(((x, y, z), radius))
            case _:
                raise ValueError(
                    f"sphere {index} must be [[x, y, z], radius] with finite numbers "
                    "and a positive radius"
                )
    return spheres


def _check(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="stl-find-ball check",
        description="Overlay saved spheres on an STL model in VTK without running detection.",
    )
    parser.add_argument("stl_path", type=Path, help="path to the input STL file")
    parser.add_argument("blist_path", type=Path, help="path to the saved JSON sphere list")
    args = parser.parse_args(argv)
    if not args.stl_path.is_file():
        parser.error(f"input STL file does not exist: {args.stl_path}")
    try:
        spheres = _read_blist(args.blist_path)
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(f"could not read sphere list {args.blist_path}: {exc}")

    try:
        vtk_visualization(str(args.stl_path), spheres)
    except (ImportError, OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "check":
        return _check(argv[1:])

    parser = build_parser()
    args = parser.parse_args(argv)

    stl_path: Path = args.stl_path
    if not stl_path.is_file():
        parser.error(f"input STL file does not exist: {stl_path}")
    if args.min_ball_size > args.max_ball_size:
        parser.error("--min-ball-size must not be greater than --max-ball-size")

    output_path: Path = args.output or stl_path.with_suffix(".blist")
    if output_path.resolve() == stl_path.resolve():
        parser.error("the JSON output path must not overwrite the input STL file")
    if not output_path.parent.is_dir():
        parser.error(f"output directory does not exist: {output_path.parent}")

    with contextlib.ExitStack() as stack:
        if args.quiet:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        spheres = locate_sphere_in_stl(
            stl_path=str(stl_path),
            k=args.k,
            dist_tol_ratio=args.dist_tol_ratio,
            merge_ball_tol_ratio=args.merge_ball_tol_ratio,
            min_cluster_size=args.min_cluster_size,
            max_ball_siz=args.max_ball_size,
            max_ball_cnt=args.max_ball_count,
            max_sample_points=args.max_sample_points,
            min_ball_size=args.min_ball_size,
            batch_size=args.batch_size,
        )

    # Keep the JSON shape documented in README, which stores each center and radius.
    output_data = [sphere[:2] for sphere in spheres]
    try:
        with output_path.open("w", encoding="utf-8") as output_file:
            json.dump(output_data, output_file, indent=4)
            output_file.write("\n")
    except OSError as exc:
        parser.exit(1, f"{parser.prog}: could not write {output_path}: {exc}\n")

    if args.visualize:
        if args.quiet:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
                io.StringIO()
            ):
                vtk_visualization(str(stl_path), spheres, dist_tol_ratio=args.dist_tol_ratio)
        else:
            vtk_visualization(str(stl_path), spheres, dist_tol_ratio=args.dist_tol_ratio)

    if not args.quiet:
        print(f"Detected {len(spheres)} sphere(s). Results saved to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
