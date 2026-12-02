"""Cosmos Transfer stage: export clips as control videos + specs, and import the generated videos as a new image set.

The labels never change: Cosmos is conditioned on edges, depth and segmentation of the rendered clip, so the parts
stay where they were rendered and every label of the clip still applies to the generated frames. The import step
measures how well that holds (:func:`alignment_score`) and can drop clips where it does not.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger("worldsynth")

DEFAULT_SPEC = {
    "model_mode": "video2video",
    "resolution": "480",
    "aspect_ratio": "16,9",
    "shift": 10.0,
    "num_steps": 50,
    "seed": 2026,
    "num_video_frames_per_chunk": 121,
    "num_conditional_frames": 1,
    "num_first_chunk_conditional_frames": 0,
    "share_vision_temporal_positions": True,
    "negative_metadata_mode": "none",
    "negative_prompt_keep_metadata": False,
    "guidance": 3.0,
    "control_guidance": 1.5,
    "emphasize_control_in_prompt": False,
}
"""Spec fields from the Cosmos3 Transfer runs that worked on the DGX Spark."""

DEFAULT_CONTROLS = {
    "edge": {"weight": 1.0, "preset_edge_threshold": "medium"},
    "depth": {"weight": 0.5},
    "seg": {"weight": 0.5},
}


MODELS = ("Cosmos3-Nano", "Cosmos3-Nano-Sim-Transfer")
"""Cosmos models run_transfer.sh can run. Nano mixes several controls; Sim-Transfer (a few-step model post-trained
on simulator-rendered controls) takes one control, 4 steps and guidance 1 from its own defaults file."""

SIM_TRANSFER_SPEC = {"resolution": "480", "aspect_ratio": "16,9", "seed": 2025}
"""Spec fields for Cosmos3-Nano-Sim-Transfer; the rest comes from its sample_args.json (see run_transfer.sh)."""

SINGLE_CONTROL_MODELS = ("Cosmos3-Nano-Sim-Transfer",)

SIM_TRANSFER_FIXED = (
    "num_steps", "guidance", "control_guidance", "control_guidance_interval", "shift", "sigma_max",
    "num_video_frames_per_chunk", "num_conditional_frames", "num_first_chunk_conditional_frames",
)  # fmt: skip
"""Sampling fields of the distilled Sim-Transfer recipe (4 steps, guidance 1, no RGB prefix); overrides of these are
dropped so the Nano settings of the GUI or pipeline cannot change it."""


def main_control(controls: dict) -> str:
    """The control a single-control model uses: the one with the highest weight (edge, depth, seg, blur on ties)."""
    order = ["edge", "depth", "seg", "blur"]
    return max(controls, key=lambda c: (controls[c].get("weight", 1.0), -order.index(c) if c in order else -9))


COSMOS_OUTPUT_SIZES = {
    ("256", "16,9"): (320, 192),
    ("256", "1,1"): (256, 256),
    ("480", "16,9"): (832, 480),
}
"""Output (width, height) per Cosmos3 resolution preset and aspect ratio, measured on the DGX Spark."""

ASPECT_TOLERANCE = 0.005


def check_aspect(dataset_size: tuple[int, int], output_size: tuple[int, int]):
    """Raise if the dataset and the Cosmos output differ in aspect ratio.

    Cosmos center-crops its input to the output aspect ratio. Stretching the output back to the dataset size would
    then shift every label toward the image borders, so the aspect ratios have to match.
    """
    (w, h), (cw, ch) = dataset_size, output_size
    if abs(w / h - cw / ch) > ASPECT_TOLERANCE * cw / ch:
        raise ValueError(
            f"Dataset images are {w}x{h} (aspect {w / h:.3f}) but Cosmos outputs {cw}x{ch} (aspect {cw / ch:.3f}). "
            f"Cosmos crops to its aspect ratio, which would misalign the labels. Render the dataset at "
            f"{round(h * cw / ch)}x{h} (dataset.resolution=[{round(h * cw / ch)},{h}]) or another size with the "
            f"aspect {cw}:{ch}."
        )


# ---------------------------------------------------------------------------------------------------------------------
# control videos


def depth_to_control(depths_mm: list[np.ndarray], detail: float = 0.0) -> list[np.ndarray]:
    """Depth maps [mm] of one clip to 8-bit RGB frames, near = bright (like monocular depth estimators output).

    Normalized with one inverse-depth range for the whole clip so brightness does not flicker between frames.
    Over the whole floor-to-pile range 8 bits leave a few mm per grey level, so a part's ribs, pads and chamfers end
    up as barely visible steps. ``detail`` > 0 adds the fine relief back, amplified ``detail`` times: the difference
    to an edge-preserving (bilateral) smoothing, so big steps between parts stay as they are and get no halo.
    """
    inv = [np.where(d > 0, 1000.0 / np.maximum(d, 1), 0.0) for d in depths_mm]
    valid = np.concatenate([x[x > 0] for x in inv]) if inv else np.array([1.0])
    lo, hi = np.percentile(valid, [0.5, 99.9]) if valid.size else (0.0, 1.0)
    out = []
    for x in inv:
        g = np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1).astype(np.float32)
        if detail > 0:
            g = np.clip(g + detail * (g - cv2.bilateralFilter(g, 9, 0.03, 4)), 0, 1)
        g = (g * 255).astype(np.uint8)
        out.append(np.repeat(g[..., None], 3, axis=2))
    return out


def segmentation_to_control(segs: list[np.ndarray], seed: int = 0) -> list[np.ndarray]:
    """Segment-id maps of one clip to RGB frames with a fixed random color per id (0 = black)."""
    max_id = max(int(s.max()) for s in segs) if segs else 0
    rng = np.random.default_rng(seed)
    palette = rng.integers(40, 256, size=(max_id + 1, 3), dtype=np.uint8)
    palette[0] = 0
    return [palette[s] for s in segs]


def write_video(path: Path, frames: list[np.ndarray], fps: int, size: tuple[int, int] | None = None):
    """H.264 mp4 at high quality; ``size`` = (width, height) to resize first."""
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    if size is not None:
        frames = [cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames]
    imageio.mimwrite(path, frames, fps=fps, codec="libx264", quality=9, macro_block_size=1, pixelformat="yuv420p")


def read_video(path: Path) -> list[np.ndarray]:
    import imageio.v2 as imageio

    return [np.asarray(f)[..., :3] for f in imageio.mimread(path, memtest=False)]


def chunk_frames(num_frames: int) -> int:
    """Smallest Cosmos chunk length (4k + 1 frames, from the video tokenizer's 4x time compression) that holds
    ``num_frames``."""
    return 4 * max(0, -(-(num_frames - 1) // 4)) + 1


OUTPUT_NAMES = ("vision.mp4", "vision.jpg")
"""Generated output of a Cosmos job: a video, or an image for single-frame jobs."""


def find_output(job_dir: Path) -> Path | None:
    """The generated video or image in a Cosmos job's output folder, or None if the job has none yet."""
    return next((job_dir / n for n in OUTPUT_NAMES if (job_dir / n).exists()), None)


def read_output(path: Path) -> list[np.ndarray]:
    """RGB frames of a Cosmos output (see :func:`find_output`)."""
    if path.suffix == ".mp4":
        return read_video(path)
    return [cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)]


# ---------------------------------------------------------------------------------------------------------------------
# prompts


def load_prompt(path: Path, categories: list[str]) -> dict:
    """Structured Cosmos prompt from a template; ``{parts}`` is replaced by the dataset's class names."""
    text = path.read_text()
    names = [c.replace("_", " ") for c in categories]
    parts = ", ".join(names[:-1]) + (" and " if len(names) > 1 else "") + names[-1] if names else "parts"
    return json.loads(text.replace("{parts}", parts))


CLUTTER_LOOKS = {
    "cube": ("small cardboard box", "small cardboard boxes"),
    "cylinder": ("plastic cup", "plastic cups"),
    "sphere": ("rubber ball", "rubber balls"),
    "cone": ("small plastic traffic cone", "small plastic traffic cones"),
}
"""What each clutter primitive is called in the prompt: everyday non-metal items, so Cosmos does not turn the
unlabelled clutter into objects that look like the labelled parts."""


def add_clutter_subject(prompt: dict, clutter: list[dict]) -> dict:
    """Copy of ``prompt`` with a subject describing the clip's clutter; unchanged if the clip has none.

    Mentioning clutter only when it exists keeps Cosmos from inventing extra objects in clutter-free clips.
    """
    if not clutter:
        return prompt
    counts: dict[str, int] = {}
    for item in clutter:
        counts[item["shape"]] = counts.get(item["shape"], 0) + 1
    items = []
    for shape, n in sorted(counts.items()):
        one, many = CLUTTER_LOOKS.get(shape, ("small object", "small objects"))
        items.append(f"{n} {many}" if n > 1 else f"1 {one}")
    prompt = copy.deepcopy(prompt)
    prompt.setdefault("subjects", []).append(
        {
            "description": "Unrelated everyday items: " + ", ".join(items),
            "appearance_details": "Brown corrugated cardboard, matte colored plastic and rubber; clearly not machined "
            "parts and not metal",
            "relationship": "Leftover packaging and supplies that happen to lie around, not workpieces",
            "location": "Where they lie in the scene, near the parts",
            "pose": "Resting where they lie",
            "action": "Static",
        }
    )
    return prompt


# ---------------------------------------------------------------------------------------------------------------------
# prepare


def prepare(
    dataset_dir: str | Path,
    out_dir: str | Path,
    prompt_files: list[Path],
    negative_prompt_file: Path | None,
    remote_dir: str | None = None,
    clips: list[int] | None = None,
    variants_per_clip: int = 1,
    spec_overrides: dict | None = None,
    controls: dict | None = None,
    video_size: tuple[int, int] | None = None,
    seed: int = 0,
    job_prefix: str | None = None,
    rendered_edges: bool = True,
    model: str = "Cosmos3-Nano",
    depth_detail: float = 0.0,
) -> dict:
    """Write a self-contained Cosmos batch folder for the clips of a dataset.

    Layout::

        <out_dir>/inputs/<clip>/{vision,depth,seg,edge}.mp4
        <out_dir>/prompts/<job>.json   (the look plus the clip's clutter)
        <out_dir>/specs/<job>.json     (job = <job_prefix>__<clip>__<prompt>)
        <out_dir>/manifest.json
        <out_dir>/run_batch.sh

    Args:
        remote_dir: Absolute path of ``out_dir`` on the machine that runs Cosmos; spec paths point there.
            Defaults to ``out_dir`` itself (running Cosmos on this machine).
        variants_per_clip: Number of different prompts per clip, each giving its own image set.
        controls: Control name to settings; defaults to :data:`DEFAULT_CONTROLS`. ``depth`` and ``seg`` are
            rendered by WorldSynth; ``edge`` too when the clip has ``edges`` images (see ``rendered_edges``),
            otherwise Cosmos computes it with Canny on the vision video. Other controls (e.g. ``blur``) are
            computed by Cosmos.
        video_size: Optional (width, height) to downscale the uploaded videos (e.g. the Cosmos output size).
        job_prefix: Start of every job name, unique per batch because all jobs share one Cosmos outputs folder.
            Defaults to the name of ``out_dir``.
        rendered_edges: Use the clip's rendered geometry edges (``edges`` annotation) for the edge control when
            they exist. False always lets Cosmos compute edges from the rgb render, reflections included.
        depth_detail: Fine-relief boost of the depth control (see :func:`depth_to_control`); 0 = plain depth.
        model: One of :data:`MODELS`. Single-control models keep only :func:`main_control` of ``controls``.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown Cosmos model {model!r}; choose one of {', '.join(MODELS)}")
    dataset_dir, out_dir = Path(dataset_dir), Path(out_dir)
    meta = json.loads((dataset_dir / "dataset.json").read_text())
    fps = int(meta["config"]["dataset"]["fps"])
    categories = [c["name"] for c in meta["categories"]]
    remote = Path(remote_dir) if remote_dir else out_dir.resolve()
    controls = copy.deepcopy(controls or DEFAULT_CONTROLS)
    negative = json.loads(negative_prompt_file.read_text()) if negative_prompt_file else None

    spec_overrides = dict(spec_overrides or {})
    if model == "Cosmos3-Nano-Sim-Transfer":
        if str(spec_overrides.get("resolution", "480")) != "480":
            raise ValueError(f"{model} runs at resolution 480 only, not {spec_overrides['resolution']}")
        dropped = sorted(k for k in spec_overrides if k in SIM_TRANSFER_FIXED)
        spec_overrides = {k: v for k, v in spec_overrides.items() if k not in SIM_TRANSFER_FIXED}
        if dropped:
            logger.info("%s keeps its distilled sampling; ignored: %s", model, ", ".join(dropped))
    if spec_overrides.get("aspect_ratio") == "auto":  # square cameras (e.g. 224 x 224 robot views) -> 1:1
        w, h = meta["config"]["dataset"]["resolution"]
        spec_overrides["aspect_ratio"] = "1,1" if w == h else "16,9"
    base_spec = SIM_TRANSFER_SPEC if model == "Cosmos3-Nano-Sim-Transfer" else DEFAULT_SPEC
    spec_settings = {**base_spec, **spec_overrides}
    output_size = COSMOS_OUTPUT_SIZES.get((str(spec_settings["resolution"]), str(spec_settings["aspect_ratio"])))
    if output_size is not None:
        check_aspect(tuple(meta["config"]["dataset"]["resolution"]), output_size)
    else:
        logger.warning(
            "Output size of Cosmos resolution %s / aspect %s is not known; cosmos_import checks the aspect ratio.",
            spec_settings["resolution"],
            spec_settings["aspect_ratio"],
        )

    prompts = {pf.stem: load_prompt(pf, categories) for pf in prompt_files}
    if not prompts:
        raise ValueError("At least one prompt file is needed.")
    names = sorted(prompts)

    clip_dirs = sorted(p for p in (dataset_dir / "clips").iterdir() if (p / "clip.json").exists())
    if clips is not None:
        wanted = {f"clip_{c:04d}" for c in clips}
        clip_dirs = [c for c in clip_dirs if c.name in wanted]
    offset = int(np.random.default_rng(seed).integers(len(names)))
    manifest = {"dataset": str(dataset_dir.resolve()), "fps": fps, "model": model, "jobs": []}
    groups: dict[str, int] = {}
    for clip_dir in clip_dirs:
        frames = sorted((clip_dir / "rgb").glob("*.png"))
        if not frames:
            continue
        clip_info = json.loads((clip_dir / "clip.json").read_text())
        rgb = [cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in frames]
        inputs = out_dir / "inputs" / clip_dir.name
        # Sim-Transfer is video-only (1 frame would be image mode) and generates 4k + 1 frames: pad short clips by
        # repeating the last frame; the import keeps the first len(frames)
        n_video = max(5, chunk_frames(len(frames))) if model in SINGLE_CONTROL_MODELS else len(frames)

        def pad(seq: list) -> list:
            return list(seq) + [seq[-1]] * (n_video - len(seq))

        write_video(inputs / "vision.mp4", pad(rgb), fps, video_size)
        clip_controls = dict(controls)
        for ctrl, folder in (("depth", "depth"), ("seg", "segmentation")):
            if ctrl not in clip_controls:
                continue
            images = [cv2.imread(str(clip_dir / folder / f.name), cv2.IMREAD_UNCHANGED) for f in frames]
            if any(img is None for img in images):  # e.g. demos recorded without depth or segmentation
                logger.warning("%s has no %s images; the %s control is left out", clip_dir.name, folder, ctrl)
                clip_controls.pop(ctrl)
                continue
            if ctrl == "depth":
                video = depth_to_control(images, depth_detail)
            else:
                video = segmentation_to_control(images, seed)
            write_video(inputs / f"{ctrl}.mp4", pad(video), fps, video_size)
        edge_paths = [clip_dir / "edges" / f.name for f in frames]
        clip_edges = rendered_edges and "edge" in clip_controls and all(p.exists() for p in edge_paths)
        if clip_edges:
            edge_images = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in edge_paths]
            edge_frames = [np.repeat(e[..., None], 3, axis=2) for e in edge_images]
            write_video(inputs / "edge.mp4", pad(edge_frames), fps, video_size)

        if model in SINGLE_CONTROL_MODELS and clip_controls:
            # chosen per clip among the controls it has (recorded demos may lack depth or segmentation)
            keep = main_control(clip_controls)
            clip_controls = {keep: clip_controls[keep]}
            logger.info("%s: %s takes one control: %s", clip_dir.name, model, keep)
        if not clip_controls:
            raise ValueError(f"{clip_dir.name} has none of the chosen controls")

        # round-robin over the looks so every prompt gets about the same number of clips; clips of one group
        # (e.g. the cameras of one recorded demo) get the same look so their views match
        group = clip_info.get("group", clip_dir.name)
        groups.setdefault(group, len(groups))
        start = groups[group] * max(1, variants_per_clip) + offset
        chosen = [names[(start + j) % len(names)] for j in range(min(max(1, variants_per_clip), len(names)))]
        clutter = clip_info.get("clutter", [])
        for prompt_name in chosen:
            name = f"{job_prefix or out_dir.name}__{clip_dir.name}__{prompt_name}"
            spec = {"name": name, **base_spec, **spec_overrides}
            spec.update(num_frames=n_video, fps=fps)
            if model == "Cosmos3-Nano-Sim-Transfer":
                spec["max_frames"] = n_video  # its defaults cap the clip at 121 frames
            elif len(frames) > 1 and "num_video_frames_per_chunk" not in spec_overrides:
                # Cosmos generates whole chunks: a 121-frame chunk for a 5-frame clip costs as much as 121 frames
                spec["num_video_frames_per_chunk"] = min(spec["num_video_frames_per_chunk"], chunk_frames(len(frames)))
            # one prompt per job: the look plus the clutter that is actually in this clip
            prompt = add_clutter_subject(prompts[prompt_name], clutter)
            (out_dir / "prompts").mkdir(parents=True, exist_ok=True)
            (out_dir / "prompts" / f"{name}.json").write_text(json.dumps(prompt, indent=2))
            spec["prompt_path"] = str(remote / "prompts" / f"{name}.json")
            spec["vision_path"] = str(remote / "inputs" / clip_dir.name / "vision.mp4")
            for ctrl, settings in clip_controls.items():
                spec[ctrl] = dict(settings)
                if ctrl in ("depth", "seg") or (ctrl == "edge" and clip_edges):
                    spec[ctrl]["control_path"] = str(remote / "inputs" / clip_dir.name / f"{ctrl}.mp4")
                    spec[ctrl].pop("preset_edge_threshold", None)  # only used when Cosmos computes the edges
            if negative is not None and model not in SINGLE_CONTROL_MODELS:  # Sim-Transfer runs at guidance 1
                # a negative_prompt_file is ignored once defaults set one, so embed it in the spec
                spec["negative_prompt"] = json.dumps(negative)
            (out_dir / "specs").mkdir(parents=True, exist_ok=True)
            (out_dir / "specs" / f"{name}.json").write_text(json.dumps(spec, indent=2))
            manifest["jobs"].append(
                {"name": name, "clip": clip_dir.name, "prompt": prompt_name, "num_frames": len(frames)}
                | ({"padded_to": n_video} if n_video != len(frames) else {})
            )
        edge_note = ""
        if "edge" in clip_controls:
            edge_note = " (edges from the render)" if clip_edges else " (edges from Cosmos)"
        logger.info(
            "%s: %d frames, prompts %s, controls %s%s", clip_dir.name, len(frames), list(chosen), list(clip_controls),
            edge_note,
        )  # fmt: skip

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    script = out_dir / "run_batch.sh"
    script.write_text(RUN_BATCH.format(remote=remote, model=model))
    script.chmod(0o755)
    return manifest


RUN_BATCH = """#!/bin/bash
# Run every spec of this batch with Cosmos3 Transfer, skipping specs whose output already exists.
# Uses run_transfer.sh from worldsynth/scripts/cosmos ({model} with a memory watchdog).
# Usage on the Cosmos machine: {remote}/run_batch.sh [path/to/run_transfer.sh]
set -u
export COSMOS_MODEL={model}
RUN=${{1:-$HOME/cosmos-work/run_transfer.sh}}
OUT=${{COSMOS_ROOT:-$HOME/cosmos-work/cosmos}}/cookbooks/cosmos3/generator/transfer/outputs/{model}
for spec in {remote}/specs/*.json; do
  name=$(basename "$spec" .json)
  if [ -f "$OUT/$name/vision.mp4" ] || [ -f "$OUT/$name/vision.jpg" ]; then echo "skip $name"; continue; fi
  echo "$(date +%T) $name"
  "$RUN" "$spec"
done
echo "outputs in $OUT"
"""


# ---------------------------------------------------------------------------------------------------------------------
# import


def alignment_score(image: np.ndarray, segmentation: np.ndarray, tolerance: int = 3) -> float:
    """Fraction of segment boundaries that lie within ``tolerance`` px of an image edge.

    Computed on the generated frame and on the rendered frame of the same clip, the ratio shows whether Cosmos kept
    the scene geometry (ratio near 1) or moved, dropped or invented objects (ratio well below 1).
    """
    seg = segmentation.astype(np.int32)
    boundary = np.zeros(seg.shape, dtype=bool)
    boundary[:, 1:] |= seg[:, 1:] != seg[:, :-1]
    boundary[1:, :] |= seg[1:, :] != seg[:-1, :]
    if not boundary.any():
        return 1.0
    # per color channel, so boundaries between parts and background of similar brightness count too
    edges = np.zeros(seg.shape, dtype=bool)
    for c in range(3):
        ch = cv2.GaussianBlur(np.ascontiguousarray(image[..., c]), (5, 5), 0)
        median = float(np.median(ch))  # thresholds adapt to the image's brightness and contrast
        edges |= cv2.Canny(ch, int(0.33 * median), int(min(255, 0.66 * median))) > 0
    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    near_edge = cv2.dilate(edges.astype(np.uint8), kernel) > 0
    return float((boundary & near_edge).sum() / boundary.sum())


def import_results(
    dataset_dir: str | Path,
    batch_dir: str | Path,
    results_dir: str | Path,
    image_dir: str = "rgb_cosmos",
    min_alignment: float = 0.5,
    score_every: int = 5,
) -> dict:
    """Copy Cosmos outputs into the dataset as ``clips/<clip>/<image_dir>[_<prompt>]/`` next to the rendered images.

    Args:
        results_dir: Folder with one ``<spec name>/vision.mp4`` per job (the Cosmos ``outputs/Cosmos3-Nano``);
            single-frame jobs have ``vision.jpg`` instead.
        min_alignment: Jobs whose alignment ratio (generated / rendered, see :func:`alignment_score`) is below this
            are reported and not imported.
        score_every: Score every n-th frame (alignment scoring is the slow part).

    Returns:
        A report with the alignment of each job, also written to ``<dataset>/annotations/<image_dir>_report.json``.
    """
    dataset_dir, batch_dir, results_dir = Path(dataset_dir), Path(batch_dir), Path(results_dir)
    manifest = json.loads((batch_dir / "manifest.json").read_text())
    prompts_per_clip: dict[str, int] = {}
    for job in manifest["jobs"]:
        prompts_per_clip[job["clip"]] = prompts_per_clip.get(job["clip"], 0) + 1
    multi = max(prompts_per_clip.values(), default=1) > 1
    report = {"image_dirs": [], "jobs": []}
    for job in manifest["jobs"]:
        video = find_output(results_dir / job["name"])
        entry = {"name": job["name"], "clip": job["clip"], "prompt": job["prompt"], "status": "missing"}
        report["jobs"].append(entry)
        if video is None:
            logger.warning("missing output %s/vision.mp4", results_dir / job["name"])
            continue
        clip_dir = dataset_dir / "clips" / job["clip"]
        rendered = sorted((clip_dir / "rgb").glob("*.png"))
        frames = read_output(video)
        h, w = cv2.imread(str(rendered[0])).shape[:2]
        entry["output_size"] = list(frames[0].shape[1::-1])
        entry["output_frames"] = len(frames)
        try:
            check_aspect((w, h), tuple(entry["output_size"]))
        except ValueError as e:
            entry["status"] = "aspect_mismatch"
            logger.error("%s not imported: %s", job["name"], e)
            continue
        if job.get("padded_to") and len(frames) > len(rendered):  # drop the frames prepare repeated at the end
            frames = frames[: len(rendered)]
        if len(frames) != len(rendered):
            # keep frames aligned with labels by timestamp if Cosmos changed the frame count
            logger.warning(
                "%s: %d generated vs %d rendered frames; resampling", job["name"], len(frames), len(rendered)
            )
            idx = np.round(np.linspace(0, len(frames) - 1, len(rendered))).astype(int)
            frames = [frames[i] for i in idx]
        frames = [cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC) for f in frames]

        ratios = []
        for i in range(0, len(rendered), max(1, score_every)):
            seg_path = clip_dir / "segmentation" / rendered[i].name
            seg = cv2.imread(str(seg_path if seg_path.exists() else clip_dir / "instance" / rendered[i].name), -1)
            ref = alignment_score(cv2.cvtColor(cv2.imread(str(rendered[i])), cv2.COLOR_BGR2RGB), seg)
            gen = alignment_score(frames[i], seg)
            ratios.append(gen / max(ref, 1e-6))
        entry["alignment"] = round(float(np.median(ratios)), 3)
        entry["alignment_min"] = round(float(np.min(ratios)), 3)
        if entry["alignment"] < min_alignment:
            entry["status"] = "rejected"
            logger.warning("%s rejected: alignment %.2f < %.2f", job["name"], entry["alignment"], min_alignment)
            continue
        target = f"{image_dir}_{job['prompt']}" if multi else image_dir
        out = clip_dir / target
        out.mkdir(parents=True, exist_ok=True)
        for f, path in zip(frames, rendered, strict=True):
            cv2.imwrite(str(out / path.name), cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        entry["status"] = "imported"
        entry["image_dir"] = target
        if target not in report["image_dirs"]:
            report["image_dirs"].append(target)
        logger.info("%s -> %s (alignment %.2f)", job["name"], out, entry["alignment"])
    (dataset_dir / "annotations").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "annotations" / f"{image_dir}_report.json").write_text(json.dumps(report, indent=2))
    return report
