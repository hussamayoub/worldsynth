"""Drop the parts of a clip into a pile with PhysX (scene.drop), so every clip shows a new, physically settled pile.

All physics (scene, rigid bodies, colliders, guide walls) goes into a temporary sublayer of the session layer that is
removed afterwards; only the resting poses of the parts remain on the stage.
"""

from __future__ import annotations

import logging

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from .config import DropCfg
from .randomize import quat_to_matrix

logger = logging.getLogger(__name__)

DT = 1.0 / 120.0
"""Physics time step [s]."""

SCENE_PATH = "/WorldSynthPhysicsScene"


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Uniformly random 3x3 rotation (normalized Gaussian quaternion)."""
    q = rng.normal(size=4)
    return quat_to_matrix(q / np.linalg.norm(q))


def start_poses(
    rng: np.random.Generator,
    points: list[np.ndarray],
    area: tuple[tuple[float, float], tuple[float, float]],
    floor: float,
) -> list[np.ndarray]:
    """World poses to drop the parts from (``points``: mesh points of each part in its frame [m]).

    Each part gets a random orientation, preferring ones whose footprint fits the area, is placed with its whole
    extent inside the area (a part starting through a wall gets pushed out of the box) and stacked on the boxes of
    the parts below it, so long parts start lying in layers close above the surface instead of in a tall column.
    """
    (x0, x1), (y0, y1) = area
    boxes: list[tuple[np.ndarray, np.ndarray]] = []
    poses = []
    for pts in points:
        best = None
        for _ in range(30):
            rot = random_rotation(rng)
            q = np.asarray(pts, dtype=float) @ rot.T
            lo, hi = q.min(axis=0), q.max(axis=0)
            overflow = max(0.0, hi[0] - lo[0] - (x1 - x0)) + max(0.0, hi[1] - lo[1] - (y1 - y0))
            if best is None or overflow < best[0] - 1e-9 or (overflow == best[0] and hi[2] - lo[2] < best[3][2]):
                best = (overflow, rot, lo, hi - lo)
            if overflow == 0.0 and rng.random() < 0.5:  # fits: keep some variety instead of always the flattest
                break
        _, rot, lo, size = best
        free_x, free_y = (x1 - x0) - size[0], (y1 - y0) - size[1]
        bx = x0 + (rng.uniform(0, free_x) if free_x > 0 else free_x / 2)
        by = y0 + (rng.uniform(0, free_y) if free_y > 0 else free_y / 2)
        bz = floor + 0.01
        for blo, bhi in boxes:  # stack on every placed box it overlaps in xy
            if bx < bhi[0] and blo[0] < bx + size[0] and by < bhi[1] and blo[1] < by + size[1]:
                bz = max(bz, bhi[2] + 0.01)
        box_lo = np.array([bx, by, bz])
        boxes.append((box_lo, box_lo + size))
        t = np.eye(4)
        t[:3, :3], t[:3, 3] = rot, box_lo - lo
        poses.append(t)
    return poses


def _box(stage: Usd.Stage, path: str, center, size):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.CreatePurposeAttr(UsdGeom.Tokens.guide)  # never rendered
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    xf.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def _walls(stage, area, floor: float, height: float):
    """Floor slab under the area and four guide walls around it, ``height`` above the floor (0: no walls)."""
    (x0, x1), (y0, y1) = area
    cx, cy, sx, sy, t = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, 0.1
    _box(stage, "/WorldSynthDrop/floor", (cx, cy, floor - t / 2), (sx + 2, sy + 2, t))
    if height <= 0:
        return
    z = floor + height / 2
    _box(stage, "/WorldSynthDrop/wall_x0", (x0 - t / 2, cy, z), (t, sy + 2 * t, height))
    _box(stage, "/WorldSynthDrop/wall_x1", (x1 + t / 2, cy, z), (t, sy + 2 * t, height))
    _box(stage, "/WorldSynthDrop/wall_y0", (cx, y0 - t / 2, z), (sx, t, height))
    _box(stage, "/WorldSynthDrop/wall_y1", (cx, y1 + t / 2, z), (sx, t, height))


def _set_pose(stage: Usd.Stage, path: str, t: np.ndarray):
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(Gf.Matrix4d(np.asarray(t, dtype=float).T.tolist()))


def _simulate(stage, cfg: DropCfg, bodies: list[str], area, floor: float, wall_height: float, seconds: float):
    """One simulation from the current USD poses; returns the bodies' world poses afterwards."""
    from omni.physx import get_physx_interface

    drop_root = stage.GetPrimAtPath("/WorldSynthDrop")
    for p in drop_root.GetChildren() if drop_root.IsValid() else []:
        stage.RemovePrim(p.GetPath())
    _walls(stage, area, floor, wall_height)
    physx = get_physx_interface()
    physx.start_simulation()
    steps = int(round(seconds / DT))
    for i in range(steps):
        physx.update_simulation(DT, i * DT)
    poses = {}
    for path in bodies:
        tr = physx.get_rigidbody_transformation(path)
        x, y, z, w = (float(v) for v in tr["rotation"])  # PhysX: x, y, z, w
        t = np.eye(4)
        t[:3, :3] = quat_to_matrix([w, x, y, z])
        t[:3, 3] = [float(v) for v in tr["position"]]
        poses[path] = t
    physx.reset_simulation()
    return poses


def drop_parts(
    stage: Usd.Stage,
    rng: np.random.Generator,
    parts: list[tuple[str, np.ndarray]],
    static_paths: list[str],
    area: tuple[tuple[float, float], tuple[float, float]],
    floor: float,
    cfg: DropCfg,
) -> dict[str, np.ndarray | None]:
    """Drop parts into a pile and return each part's resting world pose (None: it left the area).

    Args:
        parts: Prim path of each part root (its parent must have an identity transform) and points of its mesh in
            the part frame [m], [N, 3]. The part's meshes get colliders (``cfg.collision``); a part counts as in the
            box only if all points end up inside the area and below the wall top (2 cm tolerance), so parts lying
            across the rim or sticking out above it are left out.
        static_paths: Other prims the parts land on (e.g. clutter), as static colliders.
        area: xy placement area [m]; the guide walls stand on its border.
        floor: z of the surface the parts fall onto [m].
    """
    from pxr import PhysxSchema  # Isaac Sim only

    root = stage.GetRootLayer()
    if not stage.GetPrimAtPath(SCENE_PATH).IsValid():
        # one physics scene for the whole run (PhysX complains when scenes come and go between clips); without
        # bodies it simulates nothing while the frames are rendered
        scene = UsdPhysics.Scene.Define(stage, SCENE_PATH)
        scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
        scene.CreateGravityMagnitudeAttr(9.81)
        PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateTimeStepsPerSecondAttr(int(round(1 / DT)))
    temp = Sdf.Layer.CreateAnonymous("worldsynth_drop")
    session = stage.GetSessionLayer()
    session.subLayerPaths.insert(0, temp.identifier)
    try:
        stage.SetEditTarget(Usd.EditTarget(temp))
        for path in static_paths:
            UsdPhysics.CollisionAPI.Apply(stage.GetPrimAtPath(path))
        paths = [p[0] for p in parts]
        starts = start_poses(rng, [p[1] for p in parts], area, floor)
        for path, t in zip(paths, starts, strict=True):
            prim = stage.GetPrimAtPath(path)
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr(float(cfg.density))
            for p in Usd.PrimRange(prim):
                if p.IsA(UsdGeom.Mesh):
                    UsdPhysics.CollisionAPI.Apply(p)
                    UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr(cfg.collision)
                    mat = UsdPhysics.MaterialAPI.Apply(p)
                    mat.CreateStaticFrictionAttr(float(cfg.friction))
                    mat.CreateDynamicFrictionAttr(float(cfg.friction) * 0.8)
            _set_pose(stage, path, t)
        tops = [(np.asarray(pts, dtype=float) @ t[:3, :3].T + t[:3, 3])[:, 2].max()
                for (_, pts), t in zip(parts, starts, strict=True)]  # fmt: skip
        tall = max(tops) - floor + 0.3
        # 1) fall inside tall walls, so nothing bounces away; 2) settle again with walls of the final height, so
        # parts leaning on the guide walls above that height fall into the pile
        poses = _simulate(stage, cfg, paths, area, floor, tall, cfg.settle_time * 0.6)
        for path, t in poses.items():
            _set_pose(stage, path, t)
        poses = _simulate(stage, cfg, paths, area, floor, cfg.wall_height, cfg.settle_time * 0.4)
        # 3) take out parts outside the box and let the rest settle again, so nothing rests on a removed part
        top = floor + cfg.wall_height if cfg.wall_height > 0 else None
        points = dict(parts)
        removed: set[str] = set()
        for _ in range(3):
            out = [p for p in paths if p not in removed and not inside_area(poses[p], points[p], area, floor, top)]
            if not out:
                break
            removed.update(out)
            for p in out:  # out of the simulation (in the temporary layer; deactivating prims confuses the renderer)
                prim = stage.GetPrimAtPath(p)
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                for q in Usd.PrimRange(prim):
                    if q.HasAPI(UsdPhysics.CollisionAPI):
                        UsdPhysics.CollisionAPI(q).CreateCollisionEnabledAttr(False)
            active = [p for p in paths if p not in removed]
            for p in active:
                _set_pose(stage, p, poses[p])
            if not active:
                break
            poses.update(_simulate(stage, cfg, active, area, floor, cfg.wall_height, cfg.settle_time * 0.3))
    finally:
        from omni.physx import get_physx_interface

        session.subLayerPaths.remove(temp.identifier)
        stage.SetEditTarget(Usd.EditTarget(root))
        get_physx_interface().release_physics_objects()  # the next clip starts without this clip's bodies
    out = {}
    for path, pts in parts:  # still outside after the last re-settle: left out as well
        ok = path not in removed and inside_area(poses[path], pts, area, floor, top)
        out[path] = poses[path] if ok else None
    left = sum(v is None for v in out.values())
    if left:
        logger.info("%d of %d dropped parts did not end up inside the area and are not in this clip", left, len(out))
    return out


def inside_area(
    t: np.ndarray, points_local: np.ndarray, area, floor: float, top: float | None = None, tol: float = 0.02
) -> bool:
    """Whether a part at world pose ``t`` lies inside the box: every mesh point within ``area`` and below ``top``
    (the wall top; None: no limit) up to ``tol`` [m], and the part on the surface (not fallen below it)."""
    pts = np.asarray(points_local, dtype=float) @ t[:3, :3].T + t[:3, 3]
    (x0, x1), (y0, y1) = area
    in_xy = (pts[:, 0] >= x0 - tol) & (pts[:, 0] <= x1 + tol) & (pts[:, 1] >= y0 - tol) & (pts[:, 1] <= y1 + tol)
    below_top = top is None or pts[:, 2].max() <= top + tol
    return bool(in_xy.all() and below_top and pts[:, 2].min() > floor - 0.05)
