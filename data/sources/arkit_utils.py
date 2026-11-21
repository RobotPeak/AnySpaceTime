# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


"""ARKit selection and native camera trajectory readers."""
import cv2
import numpy as np


def load_selected_images(pair_path):
    try:
        pair_file = np.load(pair_path, allow_pickle=True)
        return set(pair_file["selection"].tolist())
    except Exception:
        return None


def read_trajectory(traj_path):
    timestamps = []
    poses_c2w = []

    with open(traj_path, "r", encoding="utf-8") as f:
        for line in f:
            tokens = line.split()
            if len(tokens) != 7:
                continue

            timestamps.append(float(tokens[0]))
            rvec = np.array([float(tokens[1]), float(tokens[2]), float(tokens[3])], dtype=np.float32)
            rotation, _ = cv2.Rodrigues(rvec)
            translation = np.array([float(tokens[4]), float(tokens[5]), float(tokens[6])], dtype=np.float32)

            w2c = np.eye(4, dtype=np.float32)
            w2c[:3, :3] = rotation
            w2c[:3, 3] = translation
            poses_c2w.append(np.linalg.inv(w2c))

    return np.array(timestamps, dtype=np.float64), np.array(poses_c2w, dtype=np.float32)


def nearest_pose(ts_img, traj_ts, poses_c2w):
    if len(traj_ts) == 1:
        return poses_c2w[0]
    idx = int(np.clip(np.searchsorted(traj_ts, ts_img), 1, len(traj_ts) - 1))
    left = idx - 1
    right = idx
    if abs(traj_ts[right] - ts_img) < abs(ts_img - traj_ts[left]):
        return poses_c2w[right]
    return poses_c2w[left]
