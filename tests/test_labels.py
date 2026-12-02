import json

import numpy as np
import pytest

from worldsynth import labels as L


def test_rle_matches_pycocotools_reference():
    # reference string from pycocotools.mask.encode for this mask
    m = np.zeros((6, 7), dtype=bool)
    m[1:4, 2:6] = True
    m[5, 0] = True
    m[0, 6] = True
    assert L.rle_encode(m) == {"size": [6, 7], "counts": "5172L00000ON3"}


@pytest.mark.parametrize("seed", range(5))
def test_rle_roundtrip(seed):
    rng = np.random.default_rng(seed)
    m = rng.random((37, 53)) < 0.3
    m[0, 0] = bool(seed % 2)  # masks starting with a foreground pixel need a leading zero run
    assert np.array_equal(L.rle_decode(L.rle_encode(m)), m)


def test_bbox_from_mask_is_max_exclusive():
    m = np.zeros((10, 10), dtype=bool)
    m[2:5, 3:8] = True
    assert L.bbox_from_mask(m) == [3, 2, 8, 5]
    assert L.bbox_from_mask(np.zeros((4, 4), dtype=bool)) is None


def test_project_center_and_depth_encoding():
    k = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    uv = L.project(k, np.array([[0.0, 0.0, 2.0], [0.2, -0.1, 1.0]]))
    np.testing.assert_allclose(uv, [[320, 240], [420, 190]])
    d = L.encode_depth_mm(np.array([[0.5, np.inf], [np.nan, 70.0]]))
    np.testing.assert_array_equal(d, [[500, 0], [0, 0]])


def _write_dataset(root, ignore_second: bool):
    (root / "clips" / "clip_0000" / "labels").mkdir(parents=True)
    (root / "clips" / "clip_0000" / "rgb").mkdir()
    (root / "dataset.json").write_text(json.dumps({"categories": [{"id": 1, "name": "bracket"}]}))
    mask = np.zeros((4, 6), dtype=bool)
    mask[1:3, 2:5] = True
    obj = {
        "instance_id": 1,
        "class_id": 1,
        "bbox_2d": [2, 1, 5, 3],
        "pixel_area": 6,
        "mask_rle": L.rle_encode(mask),
        "ignore": False,
        "visible_fraction": 1.0,
    }
    objs = [obj, {**obj, "instance_id": 2, "ignore": ignore_second}]
    label = {"width": 6, "height": 4, "objects": objs}
    (root / "clips" / "clip_0000" / "labels" / "000000.json").write_text(json.dumps(label))
    (root / "clips" / "clip_0000" / "rgb" / "000000.png").write_bytes(b"")


def test_build_coco(tmp_path):
    _write_dataset(tmp_path, ignore_second=True)
    coco = L.build_coco(tmp_path)
    assert [i["file_name"] for i in coco["images"]] == ["clips/clip_0000/rgb/000000.png"]
    a, b = coco["annotations"]
    assert a["bbox"] == [2, 1, 3, 2] and a["area"] == 6 and a["iscrowd"] == 0
    assert b["iscrowd"] == 1  # ignored objects become crowd regions
    assert (tmp_path / "annotations" / "coco_rgb.json").exists()
    # frames without an image in a requested folder are skipped
    assert L.build_coco(tmp_path, ["rgb", "rgb_cosmos"])["images"][0]["source"] == "rgb"
    # pick export needs the stacking labels
    with pytest.raises(ValueError, match="no stacking labels"):
        L.build_coco(tmp_path, pick=True)


def test_build_pick_coco(tmp_path):
    _write_dataset(tmp_path, ignore_second=False)
    label_file = tmp_path / "clips" / "clip_0000" / "labels" / "000000.json"
    label = json.loads(label_file.read_text())
    label["objects"][0].update(is_top=True, layer=0)
    label["objects"][1].update(is_top=False, layer=1)
    label_file.write_text(json.dumps(label))
    coco = L.build_coco(tmp_path, pick=True)
    assert [c["name"] for c in coco["categories"]] == ["bracket_top", "bracket_covered"]
    names = {c["id"]: c["name"] for c in coco["categories"]}
    assert [names[a["category_id"]] for a in coco["annotations"]] == ["bracket_top", "bracket_covered"]
    assert [a["layer"] for a in coco["annotations"]] == [0, 1]
    assert (tmp_path / "annotations" / "coco_pick_rgb.json").exists()


def test_stacking_finds_parts_lying_on_others():
    h, w = 60, 80
    ids = np.zeros((h, w), np.int64)
    amodal = {i: np.zeros((h, w), bool) for i in (1, 2, 3, 4, 5)}
    amodal[1][10:30, 10:50] = True  # part 1 lies under part 2 ...
    amodal[2][20:40, 30:60] = True  # ... which lies under part 3
    amodal[3][35:50, 40:55] = True
    amodal[4][45:58, 0:20] = True  # parts 4 and 5 only touch along a column
    amodal[5][45:58, 20:35] = True
    for i in (1, 4, 5, 2, 3):  # paint bottom to top: visible ids
        ids[amodal[i]] = i
    ids[10:13, 10:50] = 0  # a bin rim (unlabelled geometry) over part 1's upper edge
    st = L.stacking(ids, amodal, min_px=20, min_fraction=0.01, contact_px=2)
    assert st[1]["occluded_by"].keys() == {2} and st[2]["occluded_by"].keys() == {3}
    assert st[2]["covers"].keys() == {1} and st[3]["covers"].keys() == {2}
    assert [st[i]["layer"] for i in (3, 2, 1)] == [0, 1, 2]
    assert st[3]["is_top"] and not st[2]["is_top"] and not st[1]["is_top"]
    assert st[4]["is_top"] and st[5]["is_top"]  # touching is not covering
    assert st[1]["occluded_by_scene"] > 0  # the rim is recorded but does not make part 1 "covered"
    # interlocked parts (each covers the other somewhere) share a layer instead of counting up around the loop
    ids2 = np.zeros((40, 80), np.int64)
    am = {1: np.zeros((40, 80), bool), 2: np.zeros((40, 80), bool), 3: np.zeros((40, 80), bool)}
    am[1][5:35, 5:75] = True
    am[2][5:35, 5:75] = True
    am[3][10:30, 30:50] = True  # lies on both
    ids2[5:35, 5:40], ids2[5:35, 40:75] = 1, 2  # 1 on top at the left, 2 on top at the right
    ids2[10:30, 30:50] = 3
    st2 = L.stacking(ids2, am, min_px=20)
    assert st2[1]["occluded_by"].keys() == {2, 3} and st2[2]["occluded_by"].keys() == {1, 3}
    assert st2[3]["layer"] == 0 and st2[1]["layer"] == st2[2]["layer"] == 1
    # a tiny overlap below the thresholds does not count
    tiny = L.stacking(ids, amodal, min_px=10_000)
    assert all(d["is_top"] for d in tiny.values())


def test_edge_image_marks_geometry_not_smooth_surfaces():
    h, w = 40, 60
    ids = np.zeros((h, w), np.int64)
    ids[:, 30:] = 2  # two parts side by side
    depth = np.full((h, w), 1.0)
    depth[10:20, 5:15] = 1.2  # a hole in part 0 (depth step of 20 %)
    normals = np.zeros((h, w, 3))
    normals[..., 2] = 1.0
    normals[25:, :20] = [1.0, 0.0, 0.0]  # a 90 degree crease inside part 0
    # part 2: a smooth curve, 1 degree between neighbouring columns, no crease
    ang = np.radians(np.arange(30))
    normals[:, 30:] = np.stack([np.sin(ang), np.zeros(30), np.cos(ang)], axis=-1)[None]
    e = L.edge_image(ids, depth, normals, crease_angle=30.0, depth_jump=0.02) > 0
    assert e[:, 30].all()  # boundary between the two instances
    assert e[10, 5:15].all() and e[15, 5] and e[15, 15]  # outline of the hole
    assert e[25, 0:20].all() and e[30, 20]  # the crease
    assert not e[2:8, 32:58].any()  # smooth curve on part 2
    assert not e[2:8, 18:28].any()  # flat area on part 0
    # missing depth and zero normals (no surface) do not draw edges by themselves
    depth[:, 40:] = 0.0
    normals[:, 40:] = 0.0
    assert not (L.edge_image(ids, depth, normals) > 0)[:, 41:].any()
