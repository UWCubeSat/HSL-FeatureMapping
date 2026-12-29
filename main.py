"""Production orchestration and command-line entry point."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import cv2
import numpy as np

from dataset import ensure_feature_database, DATASET_PATHS, BACKENDS, REF_LENSES
from geometry import Attitude, CAMERA_FOCAL_LENGTH_PX, GroundLocation, SatellitePosition
from position import PositionResult, identify_position
from redirection import redirect


@dataclass(frozen=True)
class Request:
    image_path: Path
    dataset: str
    current_camera: str
    lighting: str
    attitude: Attitude
    rough_position: SatellitePosition | None = None
    backend: str = "sift"
    seed: int = 0


@dataclass(frozen=True)
class Result:
    status: str
    position: PositionResult
    ground_location: GroundLocation | None = None
    recommendation: Mapping[str, object] | None = None
    message: str | None = None


# Load fixed feature and optional empirical-success artifacts for one mode.
def load_runtime(mode: str) -> dict:
    feature_dir = ensure_feature_database(mode)
    success_path = feature_dir / "success_model.json"
    sweep_path = feature_dir / "random_attitude_comparison.json"
    success_model = json.loads(success_path.read_text(encoding="utf-8")) if success_path.is_file() else {"groups": []}
    sweep = json.loads(sweep_path.read_text(encoding="utf-8")) if sweep_path.is_file() else {}
    return {"feature_dir": feature_dir, "success_model": success_model, "sweep": sweep}


# Read one production query image as RGB.
def _read_query_image(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Unable to read query image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# Convert typed pipeline output into stable JSON-compatible values.
def serialize_result(result: Result) -> dict:
    output = {
        "status": result.status,
        "position": {
            "status": result.position.status,
            "ground_location": asdict(result.position.ground_location)
            if result.position.ground_location is not None else None,
            "confidence_score": result.position.confidence_score,
            "runner_up_score": result.position.runner_up_score,
            "matched_references": list(result.position.matched_references),
            "references_checked": result.position.references_checked,
        },
        "ground_location": asdict(result.ground_location) if result.ground_location else None,
        "recommendation": result.recommendation,
        "message": result.message,
    }
    return output


# Identify the current view and request a supported next observation if needed.
def run_pipeline(request: Request, runtime: Mapping[str, object]) -> Result:
    if request.dataset not in DATASET_PATHS:
        raise ValueError("Dataset must be 'mini' or 'full'")
    if request.current_camera not in REF_LENSES:
        raise ValueError("Camera must be FOUND or LOST")
    if request.backend not in BACKENDS:
        raise ValueError("Backend must be 'sift' or 'splg'")
    image = _read_query_image(request.image_path)
    feature_dir = Path(runtime["feature_dir"])
    rough = None if request.rough_position is None else (
        request.rough_position.latitude_deg, request.rough_position.longitude_deg)
    position = identify_position(
        image, feature_dir, request.current_camera, request.backend,
        rough_position=rough)
    if position.ground_location is not None:
        return Result("identified", position, position.ground_location,
                              message="The current image has a confidence-qualified position.")
    recommendation = redirect(
        image, feature_dir, request.current_camera, request.attitude,
        request.lighting, CAMERA_FOCAL_LENGTH_PX[request.current_camera],
        runtime.get("success_model", {"groups": []}),
        runtime.get("sweep", {}),
        satellite_position=None if request.rough_position is None else {
            "latitude": request.rough_position.latitude_deg,
            "longitude": request.rough_position.longitude_deg,
            "altitude_km": request.rough_position.altitude_km,
        },
        seed=request.seed,
    )
    return Result(recommendation["status"], position,
                          recommendation=recommendation)


# Define the command-line arguments for a production run.
def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Identify a query image's ground position.")
    parser.add_argument("--dataset", choices=tuple(DATASET_PATHS), required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--camera", choices=REF_LENSES, required=True)
    parser.add_argument("--lighting", choices=("day", "sunset", "night"), required=True)
    parser.add_argument("--backend", choices=BACKENDS, default="sift")
    parser.add_argument("--attitude", type=float, nargs=4, required=True)
    parser.add_argument("--rough-position", type=float, nargs=3)
    parser.add_argument("--seed", type=int, default=0)
    return parser


# Run the CLI request and print one machine-readable result.
def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    rough = SatellitePosition(*args.rough_position) if args.rough_position else None
    request = Request(
        args.image, args.dataset, args.camera, args.lighting,
        Attitude.from_xyzw(args.attitude), rough, args.backend, args.seed)
    result = run_pipeline(request, load_runtime(args.dataset))
    print(json.dumps(serialize_result(result), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
