"""Shared camera-convention conversions for LagerNVS datasets.

Multiple KwaiVGI / Unreal-rendered datasets store camera poses in Unreal's
convention and need the same conversion into LagerNVS's convention:

* column-vector camera-to-world matrices;
* right-handed world coordinates;
* OpenCV camera coordinates (x right, y down, z forward);
* translation measured in meters;
* intrinsics represented as pixel-space ``(fx, fy, cx, cy)``.

This module owns that pure math.  It is independent of any particular dataset's
directory layout or sampling policy, so fixed-camera and moving-camera loaders
can share it without entangling their sampling logic.
"""

from __future__ import annotations

import math
import re

import numpy as np
import torch


# Unreal world is left handed: X forward, Y right, Z up.  Flipping world Y
# gives the right-handed basis X forward, Y left, Z up.
UNREAL_WORLD_TO_RIGHT_HANDED = torch.diag(
    torch.tensor([1.0, -1.0, 1.0, 1.0], dtype=torch.float32)
)

# A vector in the desired OpenCV camera frame maps to Unreal camera-local as:
# OpenCV +X (right) -> Unreal +Y (right)
# OpenCV +Y (down)  -> Unreal -Z (down)
# OpenCV +Z (front) -> Unreal +X (front)
OPENCV_CAMERA_TO_UNREAL_CAMERA = torch.tensor(
    [
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=torch.float32,
)


def parse_unreal_matrix(matrix_text: str) -> torch.Tensor:
    """Parse one matrix string from a Unreal ``camera_extrinsics.json``.

    The returned matrix is still in the original Unreal row-vector storage
    convention.  Use :func:`unreal_matrix_to_opencv_c2w` for model input.
    """

    row_text = re.findall(r"\[([^\]]+)\]", matrix_text)
    if len(row_text) not in (3, 4):
        raise ValueError(f"Expected 3 or 4 matrix rows, found {len(row_text)}")
    rows = [np.fromstring(row, sep=" ", dtype=np.float32) for row in row_text]
    if any(row.shape != (4,) for row in rows):
        shapes = [tuple(row.shape) for row in rows]
        raise ValueError(f"Expected four values per matrix row, found {shapes}")
    if len(rows) == 3:
        rows.append(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    return torch.from_numpy(np.stack(rows))


def unreal_matrix_to_opencv_c2w(
    unreal_row_matrix: torch.Tensor,
    centimeters_to_meters: float = 0.01,
) -> torch.Tensor:
    """Convert a Unreal transform to LagerNVS camera-to-world.

    ``unreal_row_matrix`` stores translation in its final row (Unreal FMatrix
    row-vector storage).  The conversion changes both the world handedness and
    camera-local axes.  Changing only the camera-local axes would produce an
    improper rotation with determinant -1, i.e. a mirrored camera.
    """

    if unreal_row_matrix.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 matrix, got {tuple(unreal_row_matrix.shape)}")
    unreal_c2w = unreal_row_matrix.float().transpose(0, 1)
    c2w = (
        UNREAL_WORLD_TO_RIGHT_HANDED.to(unreal_c2w)
        @ unreal_c2w
        @ OPENCV_CAMERA_TO_UNREAL_CAMERA.to(unreal_c2w)
    )
    c2w = c2w.clone()
    c2w[:3, 3] *= float(centimeters_to_meters)
    c2w[3] = c2w.new_tensor([0.0, 0.0, 0.0, 1.0])
    return c2w


def unreal_rotator_row_matrix(
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
) -> torch.Tensor:
    """Build a Unreal FMatrix (row-vector storage) from a FRotator + translation.

    Unreal's ``FRotationMatrix`` decomposes a rotator in the order
    Yaw (Z), Pitch (Y), Roll (X); local axes are X forward, Y right, Z up.
    ``(x, y, z)`` is the translation, stored in the final row so the result can
    be fed directly to :func:`unreal_matrix_to_opencv_c2w`.
    """

    pitch = math.radians(pitch_deg)
    yaw = math.radians(yaw_deg)
    roll = math.radians(roll_deg)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(yaw), math.cos(yaw)
    sr, cr = math.sin(roll), math.cos(roll)

    return torch.tensor(
        [
            [cp * cy, cp * sy, sp, 0.0],
            [sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp, 0.0],
            [-(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy, cr * cp, 0.0],
            [float(x), float(y), float(z), 1.0],
        ],
        dtype=torch.float32,
    )


def unreal_ypr_to_opencv_c2w(
    x: float,
    y: float,
    z: float,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float,
    centimeters_to_meters: float = 0.01,
) -> torch.Tensor:
    """Convert a Syn4D per-frame ``(x, y, z, yaw, pitch, roll)`` to LagerNVS c2w.

    Syn4D's ``ground_truth/meta_exr_csv/*_camera.csv`` stores Unreal camera
    position in centimeters and orientation as a yaw/pitch/roll rotator (degrees).
    """

    row_matrix = unreal_rotator_row_matrix(x, y, z, yaw_deg, pitch_deg, roll_deg)
    return unreal_matrix_to_opencv_c2w(row_matrix, centimeters_to_meters)


def physical_intrinsics_fxfycxcy(
    image_hw: tuple[int, int],
    focal_length_mm: float = 24.0,
    sensor_hw_mm: tuple[float, float] = (23.76, 23.76),
) -> torch.Tensor:
    """Build centered pixel intrinsics from a documented sensor filmback."""

    height, width = image_hw
    sensor_h, sensor_w = sensor_hw_mm
    fx = float(focal_length_mm) / float(sensor_w) * float(width)
    fy = float(focal_length_mm) / float(sensor_h) * float(height)
    return torch.tensor(
        [fx, fy, float(width) / 2.0, float(height) / 2.0],
        dtype=torch.float32,
    )
