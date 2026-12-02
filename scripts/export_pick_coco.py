"""Export a WorldSynth dataset as COCO for training a "which part is on top" model (bin picking).

    python scripts/export_pick_coco.py output/NAME [--image_dir rgb] [--out FILE]

Every class is split into <class>_top (nothing lies on the part) and <class>_covered, from the stacking labels that
Isaac Sim generation writes (dataset.annotations contains 'stacking'). Parts flagged ignore (almost hidden) become
iscrowd regions. Needs no Isaac Sim; default output: <dataset>/annotations/coco_pick_<image_dir>.json.
"""

import argparse
from collections import Counter

from worldsynth.labels import build_coco


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", help="WorldSynth dataset folder (with dataset.json and clips/).")
    parser.add_argument(
        "--image_dir", nargs="+", default=["rgb"], help="Image folder(s) per clip: rgb (Isaac Sim), rgb_cosmos, ..."
    )
    parser.add_argument("--out", default=None, help="Output COCO file.")
    args = parser.parse_args()
    coco = build_coco(args.dataset, args.image_dir, args.out, pick=True)
    names = {c["id"]: c["name"] for c in coco["categories"]}
    counts = Counter(names[a["category_id"]] for a in coco["annotations"] if not a["iscrowd"])
    crowd = sum(a["iscrowd"] for a in coco["annotations"])
    print(f"{len(coco['images'])} images, {len(coco['annotations'])} annotations ({crowd} ignored as iscrowd)")
    for name in sorted(counts):
        print(f"  {name}: {counts[name]}")
    out = args.out or f"{args.dataset}/annotations/coco_pick_{'+'.join(args.image_dir)}.json"
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
