import numpy as np
import pytest

from worldsynth import randomize as R
from worldsynth.config import CameraCfg, load_config


def test_look_at_points_usd_camera_at_target():
    eye, target = np.array([-1.0, 0.5, 1.5]), np.array([0.1, -0.2, 0.75])
    t = R.look_at(eye, target)
    forward = -t[:3, 2]  # USD cameras look along local -z
    np.testing.assert_allclose(forward, (target - eye) / np.linalg.norm(target - eye), atol=1e-12)
    assert t[2, 1] > 0  # image up points up in the world
    np.testing.assert_allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-12)


def test_quaternion_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(20):
        r = R.random_rotation(rng)
        q = R.matrix_to_quat(r)
        assert q[0] >= 0
        np.testing.assert_allclose(R.quat_to_matrix(q), r, atol=1e-9)


def test_flat_rotations_put_each_axis_down():
    downs = {tuple(np.round(r.T @ [0, 0, -1]).astype(int)) for r in R.flat_rotations()}
    assert downs == {(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)}


def _box(size):
    import trimesh

    m = trimesh.creation.box(size)
    return np.asarray(m.vertices), np.asarray(m.faces)


def test_stable_rotations_of_flat_plate_prefer_large_faces():
    v, f = _box((0.1, 0.06, 0.01))
    rots, probs = R.stable_rotations(v, f)
    assert abs(sum(probs) - 1) < 1e-9
    best = rots[int(np.argmax(probs))]
    # the most likely resting pose has the thin axis vertical
    assert abs(abs((best @ [0, 0, 1])[2]) - 1) < 1e-6


def test_place_on_table_no_overlap_and_on_surface():
    rng = np.random.default_rng(0)
    v, _ = _box((0.05, 0.03, 0.02))
    fps = [R.footprint(v, R.flat_rotations()[i % 6]) for i in range(10)]
    occupied = []
    poses = R.place_on_table(rng, fps, ((-0.3, 0.3), (-0.2, 0.2)), 0.75, 0.01, occupied=occupied)
    placed = [(p, fp) for p, fp in zip(poses, fps, strict=True) if p is not None]
    assert len(placed) == len(occupied) >= 8
    for p, _ in placed:
        world = v @ p[:3, :3].T + p[:3, 3]
        assert world[:, 2].min() == pytest.approx(0.75)
    for i in range(len(occupied)):
        for j in range(i):
            (ci, ri), (cj, rj) = occupied[i], occupied[j]
            assert np.linalg.norm(ci - cj) >= ri + rj + 0.01 - 1e-9


def test_camera_trajectory_keeps_distance_and_target():
    rng = np.random.default_rng(3)
    cfg = CameraCfg(distance=(0.5, 0.5), distance_sweep=(0, 0), target_jitter=0.0)
    traj = R.sample_camera_trajectory(rng, cfg, [0, 0, 0.75], 5)
    for t in traj.transforms:
        assert np.linalg.norm(t[:3, 3] - [0, 0, 0.75]) == pytest.approx(0.5)


def test_load_config_overrides(tmp_path):
    cfg_file = tmp_path / "c.yaml"
    cfg_file.write_text("dataset:\n  num_clips: 3\nscene:\n  placement_area: [[-0.1, 0.1], [-0.2, 0.2]]\n")
    cfg = load_config(cfg_file, ["dataset.resolution=[640,360]", "camera.focal_length=[20,30]"])
    assert cfg.dataset.num_clips == 3
    assert cfg.dataset.resolution == (640, 360)
    assert cfg.scene.placement_area == ((-0.1, 0.1), (-0.2, 0.2))
    assert cfg.camera.focal_length == (20, 30)
    with pytest.raises(KeyError):
        load_config(None, ["dataset.num_clip=3"])


def test_default_yaml_matches_code_defaults():
    from pathlib import Path

    yaml_cfg = load_config(Path(__file__).parents[1] / "configs" / "default.yaml")
    assert yaml_cfg == load_config(None)


def test_orbit_trajectory_starts_at_scene_camera_and_orbits_target():
    t0 = R.look_at([-0.6, 0.0, 1.4], [0.0, 0.0, 0.9])
    t0[:3, :3] = t0[:3, :3] @ R.rot_z(0.2)  # some roll that must be kept
    target = R.look_target(t0, 0.9)  # roll does not move the optical axis
    np.testing.assert_allclose(target, [0.0, 0.0, 0.9], atol=1e-9)
    traj = R.orbit_trajectory(t0, target, 5, azimuth=30.0, elevation=10.0, distance=0.0)
    np.testing.assert_allclose(traj[0], t0, atol=1e-12)
    d0 = np.linalg.norm(t0[:3, 3] - target)
    for t in traj:
        assert np.linalg.norm(t[:3, 3] - target) == pytest.approx(d0)
        np.testing.assert_allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-9)
    assert traj[-1][2, 3] > t0[2, 3]  # positive elevation raises the camera
    end_az = np.degrees(np.arctan2(*(traj[-1][:3, 3] - target)[1::-1]))
    start_az = np.degrees(np.arctan2(*(t0[:3, 3] - target)[1::-1]))
    assert (end_az - start_az + 180) % 360 - 180 == pytest.approx(30.0, abs=0.5)


def test_look_target_without_hit_is_in_front_of_camera():
    t = R.look_at([0, 0, 1], [1, 0, 1.5])  # looking up: never hits the plane below
    np.testing.assert_allclose(R.look_target(t, 0.0), t[:3, 3] - t[:3, 2], atol=1e-12)


def test_view_footprint_of_downward_camera():
    t = R.look_at([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], up=(0.0, 1.0, 0.0))  # 1 m above the plane, looking down
    (x0, x1), (y0, y1) = R.view_footprint(t, 20.0, 20.0, 2.0, 0.0, fill=1.0)
    # horizontal field: aperture / focal = 1 -> 1 m wide at 1 m; aspect 2 -> 0.5 m tall
    assert (x0, x1) == pytest.approx((-0.5, 0.5)) and (y0, y1) == pytest.approx((-0.25, 0.25))


def test_drop_start_poses_inside_area_and_stacked():
    from worldsynth.drop import inside_area, random_rotation, start_poses

    rng = np.random.default_rng(0)
    rod = np.array([[x, y, z] for x in (-0.45, 0.45) for y in (-0.06, 0.06) for z in (-0.05, 0.05)])  # 0.9 m long
    area = ((-0.8, 0.8), (-0.55, 0.55))  # a 1.6 x 1.1 m basket
    poses = start_poses(rng, [rod] * 12, area, floor=0.1)
    boxes = []
    for t in poses:
        pts = rod @ t[:3, :3].T + t[:3, 3]
        assert inside_area(t, rod, area, floor=0.1, tol=1e-9)  # the whole part starts inside the walls
        assert pts[:, 2].min() >= 0.1
        boxes.append((pts.min(axis=0), pts.max(axis=0)))
    for i, (alo, ahi) in enumerate(boxes):  # start boxes do not overlap
        for blo, bhi in boxes[:i]:
            assert not (np.all(alo < bhi - 1e-9) and np.all(blo < ahi - 1e-9))
    # long parts start lying in a few layers, not in a column of 12
    assert max(b[1][2] for b in boxes) < 0.1 + 12 * 0.9 / 2
    # a part counts as in the box only if all its points are inside the area
    pose = np.eye(4)
    pose[:3, 3] = [0.0, 0.0, 0.2]
    assert inside_area(pose, rod, area, floor=0.1)
    pose[0, 3] = 0.6  # one end 0.25 m past the wall at x = 0.8
    assert not inside_area(pose, rod, area, floor=0.1)
    pose[0, 3], pose[2, 3] = 0.0, 0.6
    pose[:3, :3] = [[0, 0, -1], [0, 1, 0], [1, 0, 0]]  # standing up: z 0.15 .. 1.05
    assert inside_area(pose, rod, area, floor=0.1) and not inside_area(pose, rod, area, floor=0.1, top=0.5)
    r = random_rotation(rng)
    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(r), 1.0)


def test_forged_steel_parts_are_dark_rough_steel():
    from worldsynth.config import PartMaterialCfg

    rng = np.random.default_rng(0)
    mats = [R.sample_part_material(rng, PartMaterialCfg(style="forged_steel", randomize_prob=0.0)) for _ in range(50)]
    assert all(m is not None and m["kind"] == "forged_steel" for m in mats)  # every part, randomize_prob ignored
    colors = np.array([m["diffuseColor"] for m in mats])
    assert colors.max() < 0.3 and np.ptp(colors, axis=1).max() < 0.03  # dark, no tint
    assert min(m["roughness"] for m in mats) >= 0.6
    with pytest.raises(ValueError, match="forged_steel"):
        R.sample_part_material(rng, PartMaterialCfg(style="chrome"))
