import json

import cv2
import numpy as np
import pytest

from worldsynth import cosmos


def _scene(shift: int = 0):
    seg = np.zeros((120, 160), np.uint16)
    seg[30:70, 40:90] = 1
    seg[80:110, 100:150] = 2
    img = np.full((120, 160, 3), 90, np.uint8)
    img[np.roll(seg, shift, axis=1) == 1] = (200, 60, 60)
    img[np.roll(seg, shift, axis=1) == 2] = (40, 160, 220)
    return img, seg


def test_alignment_score_detects_moved_geometry():
    img, seg = _scene()
    moved, _ = _scene(shift=25)
    assert cosmos.alignment_score(img, seg) > 0.9
    assert cosmos.alignment_score(moved, seg) < 0.5


def test_depth_control_near_is_bright_and_consistent():
    near = np.full((4, 4), 500, np.uint16)
    far = np.full((4, 4), 2000, np.uint16)
    far[0, 0] = 0  # invalid
    a, b = cosmos.depth_to_control([near, far])
    assert a.shape == (4, 4, 3) and a[1, 1, 0] > b[1, 1, 0]
    assert b[0, 0, 0] == 0


def test_depth_detail_brings_out_small_relief_without_halos():
    d = np.full((80, 120), 3200, np.uint16)  # floor 3.2 m from the camera
    d[0:6, 0:6] = 2000  # something high (e.g. a bin corner): the 8 bits span 2.0 .. 3.2 m, as in a real pile
    d[20:60, 20:100] = 2500  # a plate on the floor: a big step
    d[20:60, 55:65] = 2490  # a 10 mm rib on the plate
    plain = cosmos.depth_to_control([d])[0][..., 0].astype(int)
    boosted = cosmos.depth_to_control([d], detail=6.0)[0][..., 0].astype(int)
    edge = lambda g: g[40, 56] - g[40, 53]  # noqa: E731  (step across the rib's edge, where its outline shows)
    assert edge(plain) <= 3 and edge(boosted) >= 3 * max(edge(plain), 1)  # barely visible -> clear
    # no halo next to the big step: the floor beside the plate keeps its value
    assert abs(boosted[40, 12] - plain[40, 12]) <= 2 and abs(boosted[10, 60] - plain[10, 60]) <= 2


def _dataset(tmp_path):
    """A one-clip dataset with 3 frames, rendered edges and a look prompt."""
    ds = tmp_path / "ds"
    clip = ds / "clips" / "clip_0000"
    for d in ("rgb", "depth", "segmentation", "edges"):
        (clip / d).mkdir(parents=True)
    img, seg = _scene()
    for i in range(3):
        cv2.imwrite(str(clip / "rgb" / f"{i:06d}.png"), img)
        cv2.imwrite(str(clip / "edges" / f"{i:06d}.png"), (seg > 0).astype(np.uint8) * 255)
        cv2.imwrite(str(clip / "depth" / f"{i:06d}.png"), np.full((120, 160), 800, np.uint16))
        cv2.imwrite(str(clip / "segmentation" / f"{i:06d}.png"), seg)
    (clip / "clip.json").write_text(
        json.dumps({"clutter": [{"shape": "cube"}, {"shape": "cube"}, {"shape": "sphere"}]})
    )
    (ds / "dataset.json").write_text(
        json.dumps(
            {
                "config": {"dataset": {"fps": 20, "resolution": [1248, 720]}},
                "categories": [{"id": 1, "name": "flange_plate"}],
            }
        )
    )
    prompt = tmp_path / "look.json"
    prompt.write_text(json.dumps({"subjects": [{"description": "Parts ({parts}) on a bench"}]}))
    return ds, prompt


def test_prepare_writes_specs(tmp_path):
    ds, prompt = _dataset(tmp_path)
    manifest = cosmos.prepare(ds, tmp_path / "batch", [prompt], None, remote_dir="/remote/batch")
    (job,) = manifest["jobs"]
    spec = json.loads((tmp_path / "batch" / "specs" / f"{job['name']}.json").read_text())
    assert spec["num_frames"] == 3 and spec["fps"] == 20
    assert spec["num_video_frames_per_chunk"] == 5  # not 121: Cosmos would generate and pay for the whole chunk
    assert [cosmos.chunk_frames(n) for n in (1, 2, 5, 6, 61, 121)] == [1, 5, 5, 9, 61, 121]
    assert spec["depth"]["control_path"] == "/remote/batch/inputs/clip_0000/depth.mp4"
    assert spec["vision_path"] == "/remote/batch/inputs/clip_0000/vision.mp4"
    written = json.loads((tmp_path / "batch" / "prompts" / f"{job['name']}.json").read_text())
    assert spec["prompt_path"] == f"/remote/batch/prompts/{job['name']}.json"
    assert written["subjects"][0]["description"] == "Parts (flange plate) on a bench"
    assert written["subjects"][1]["description"].endswith("2 small cardboard boxes, 1 rubber ball")
    assert len(cosmos.read_video(tmp_path / "batch" / "inputs" / "clip_0000" / "seg.mp4")) == 3
    # rendered geometry edges replace the Canny edges Cosmos would compute from the rgb render
    assert spec["edge"] == {"weight": 1.0, "control_path": "/remote/batch/inputs/clip_0000/edge.mp4"}
    assert len(cosmos.read_video(tmp_path / "batch" / "inputs" / "clip_0000" / "edge.mp4")) == 3
    cosmos.prepare(ds, tmp_path / "canny", [prompt], None, remote_dir="/r", rendered_edges=False)
    spec = json.loads(next((tmp_path / "canny" / "specs").glob("*.json")).read_text())
    assert spec["edge"] == {"weight": 1.0, "preset_edge_threshold": "medium"}
    assert not (tmp_path / "canny" / "inputs" / "clip_0000" / "edge.mp4").exists()


def test_clutter_subject_only_when_clutter_exists():
    prompt = {"subjects": [{"description": "parts"}]}
    assert cosmos.add_clutter_subject(prompt, []) == prompt
    assert len(cosmos.add_clutter_subject(prompt, [{"shape": "cone"}])["subjects"]) == 2
    assert len(prompt["subjects"]) == 1  # the template is not modified


def test_aspect_mismatch_is_refused():
    cosmos.check_aspect((1248, 720), (832, 480))
    cosmos.check_aspect((1200, 720), (320, 192))
    with pytest.raises(ValueError, match="1248x720"):
        cosmos.check_aspect((1280, 720), (832, 480))


def test_import_single_frame_output(tmp_path):
    """Single-frame Cosmos jobs write vision.jpg instead of vision.mp4."""
    ds = tmp_path / "ds"
    clip = ds / "clips" / "clip_0000"
    for d in ("rgb", "instance"):
        (clip / d).mkdir(parents=True)
    img, seg = _scene()
    cv2.imwrite(str(clip / "rgb" / "000000.png"), img)
    cv2.imwrite(str(clip / "instance" / "000000.png"), seg)
    batch = tmp_path / "batch"
    batch.mkdir()
    job = {"name": "b__clip_0000__look", "clip": "clip_0000", "prompt": "look", "num_frames": 1}
    (batch / "manifest.json").write_text(json.dumps({"jobs": [job]}))
    out = tmp_path / "results" / job["name"]
    out.mkdir(parents=True)
    # Cosmos output size for 256 16:9 has the aspect of 160x96; the dataset here is 160x120, so render one to match
    cv2.imwrite(str(clip / "rgb" / "000000.png"), cv2.resize(img, (160, 96)))
    cv2.imwrite(str(clip / "instance" / "000000.png"), cv2.resize(seg, (160, 96), interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(str(out / "vision.jpg"), cv2.resize(img, (320, 192)), [cv2.IMWRITE_JPEG_QUALITY, 98])
    assert cosmos.find_output(out) == out / "vision.jpg"
    report = cosmos.import_results(ds, batch, tmp_path / "results")
    assert report["jobs"][0]["status"] == "imported"
    assert (clip / "rgb_cosmos" / "000000.png").exists()

    # a 2-frame clip prepare padded to 5 for Sim-Transfer: the first 2 frames are imported (resampling 5 -> 2 would
    # take frames 0 and 4, a padding frame)
    (out / "vision.jpg").unlink()
    for d in ("rgb", "instance"):
        (clip / d / "000001.png").write_bytes((clip / d / "000000.png").read_bytes())
    real = cv2.resize(img, (320, 192))[..., ::-1]
    cosmos.write_video(out / "vision.mp4", [real, real] + [np.zeros_like(real)] * 3, fps=20)
    (batch / "manifest.json").write_text(json.dumps({"jobs": [{**job, "num_frames": 2, "padded_to": 5}]}))
    assert cosmos.import_results(ds, batch, tmp_path / "results")["jobs"][0]["status"] == "imported"
    assert cv2.imread(str(clip / "rgb_cosmos" / "000001.png")).mean() > 60  # the scene, not a black padding frame


def test_prepare_cli_cosmos_settings(tmp_path):
    """The GUI's Cosmos controls reach the spec through scripts/cosmos_prepare.py."""
    import subprocess
    import sys
    from pathlib import Path

    ds, prompt = _dataset(tmp_path)
    script = Path(__file__).parents[1] / "scripts" / "cosmos_prepare.py"
    args = ["--seg", "0", "--blur", "0.4", "--blur_strength", "low", "--guidance", "4.5", "--control_guidance", "2"]
    subprocess.run(
        [sys.executable, str(script), str(ds), "--out", str(tmp_path / "b"), "--prompts", str(prompt), "--first_frame",
         "--resolution", "480", *args],
        check=True, capture_output=True,
    )  # fmt: skip
    spec = json.loads(next((tmp_path / "b" / "specs").glob("*.json")).read_text())
    assert spec["blur"] == {"weight": 0.4, "preset_blur_strength": "low"}
    assert "seg" not in spec and spec["guidance"] == 4.5 and spec["control_guidance"] == 2.0
    assert spec["num_first_chunk_conditional_frames"] == 1


def test_prepare_sim_transfer_model(tmp_path):
    """Sim-Transfer gets one control (the highest weight) and its own spec base, and run_batch.sh selects it."""
    ds, prompt = _dataset(tmp_path)
    negative = tmp_path / "neg.json"
    negative.write_text(json.dumps({"style_medium": "CGI"}))
    controls = {"edge": {"weight": 0.5}, "depth": {"weight": 1.0}, "seg": {"weight": 0.5}}
    m = cosmos.prepare(ds, tmp_path / "b", [prompt], negative, remote_dir="/r", controls=controls,
                       spec_overrides={"resolution": "480", "num_steps": 50, "guidance": 3.0, "control_guidance": 1.5},
                       model="Cosmos3-Nano-Sim-Transfer")  # fmt: skip
    spec = json.loads(next((tmp_path / "b" / "specs").glob("*.json")).read_text())
    assert spec["depth"]["control_path"] == "/r/inputs/clip_0000/depth.mp4"
    # the GUI's Nano sampling settings do not reach the distilled 4-step recipe
    assert not {"edge", "seg", "num_steps", "shift", "guidance", "control_guidance", "negative_prompt"} & spec.keys()
    # video-only and 4k + 1 frames: the 3-frame clip is padded to 5 by repeating its last frame
    assert spec["max_frames"] == spec["num_frames"] == 5 and m["model"] == "Cosmos3-Nano-Sim-Transfer"
    assert m["jobs"][0]["num_frames"] == 3 and m["jobs"][0]["padded_to"] == 5
    assert len(cosmos.read_video(tmp_path / "b" / "inputs" / "clip_0000" / "depth.mp4")) == 5
    script = (tmp_path / "b" / "run_batch.sh").read_text()
    assert "export COSMOS_MODEL=Cosmos3-Nano-Sim-Transfer" in script and "outputs/Cosmos3-Nano-Sim-Transfer" in script
    assert cosmos.main_control({"edge": {"weight": 1.0}, "seg": {"weight": 1.0}}) == "edge"  # ties: edge first
    # a clip without depth (e.g. demos recorded without it) falls back to its best remaining control
    import shutil

    shutil.rmtree(ds / "clips" / "clip_0000" / "depth")
    cosmos.prepare(ds, tmp_path / "nodepth", [prompt], None, remote_dir="/r", controls=controls,
                   model="Cosmos3-Nano-Sim-Transfer")  # fmt: skip
    spec = json.loads(next((tmp_path / "nodepth" / "specs").glob("*.json")).read_text())
    assert "depth" not in spec and spec["edge"]["control_path"] == "/r/inputs/clip_0000/edge.mp4"
    with pytest.raises(ValueError, match="resolution 480 only"):
        cosmos.prepare(ds, tmp_path / "d", [prompt], None, spec_overrides={"resolution": "256"},
                       model="Cosmos3-Nano-Sim-Transfer")  # fmt: skip
    with pytest.raises(ValueError, match="Unknown Cosmos model"):
        cosmos.prepare(ds, tmp_path / "c", [prompt], None, model="Cosmos3-Giant")
