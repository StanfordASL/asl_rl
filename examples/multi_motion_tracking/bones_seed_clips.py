"""List the paths of our recommended BONES-SEED clips, retargeted with frax: the
non-mirrored clips of the subset that MimicNow (and SuperMimic) train on"""

import argparse
import hashlib
import urllib.request
from pathlib import Path

# MimicNow's subset, as numbers into the sorted paths of the BONES-SEED G1 clips
INDICES_URL = (
    "https://raw.githubusercontent.com/wangyenjen/MimicNow/"
    "5b88138e0ceebb16f29b692da0d216090c216c86/configs/bones_seed_paper_129514_indices.txt"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bones-seed-dir", type=Path, required=True)
    parser.add_argument("--frax-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("bones_seed_clips.txt"))
    args = parser.parse_args()

    paths = sorted(
        str(p.relative_to(args.bones_seed_dir))
        for p in args.bones_seed_dir.glob("g1/csv/*/*.csv")
    )
    lines = urllib.request.urlopen(INDICES_URL).read().decode().splitlines()
    # The numbers only hold for the BONES-SEED version they were made for
    catalog = hashlib.sha256("".join(f"{p}\n" for p in paths).encode()).hexdigest()
    assert f"# catalog-sha256 {catalog}" in lines, "Another BONES-SEED version"
    names = [Path(paths[int(line)]).stem for line in lines if line[:1].isdigit()]
    # The policy is trained symmetric: mirrors add nothing
    clips = [
        f"{args.frax_dir / name}.npz\n" for name in names if not name.endswith("_M")
    ]
    args.output.write_text("".join(clips))
    print(f"Wrote {len(clips)} clips to {args.output}")


if __name__ == "__main__":
    main()
