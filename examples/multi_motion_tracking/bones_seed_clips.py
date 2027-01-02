"""Print the paths of our recommended BONES-SEED clips, retargeted with frax: the
non-mirrored clips of the subset that MimicNow (and SuperMimic) train on

    python bones_seed_clips.py <BONES_SEED_DIR> <FRAX_DIR> > clips.txt
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

# MimicNow's subset, as numbers into the sorted paths of the BONES-SEED G1 clips
INDICES_URL = (
    "https://raw.githubusercontent.com/wangyenjen/MimicNow/"
    "5b88138e0ceebb16f29b692da0d216090c216c86/configs/bones_seed_paper_129514_indices.txt"
)

bones_dir, frax_dir = map(Path, sys.argv[1:])
paths = sorted(str(p.relative_to(bones_dir)) for p in bones_dir.glob("g1/csv/*/*.csv"))
lines = urllib.request.urlopen(INDICES_URL).read().decode().splitlines()
# The numbers only hold for the BONES-SEED version they were made for
catalog = hashlib.sha256("".join(f"{p}\n" for p in paths).encode()).hexdigest()
assert f"# catalog-sha256 {catalog}" in lines, "Another BONES-SEED version"
for i in (int(line) for line in lines if line and not line.startswith("#")):
    name = Path(paths[i]).stem
    if not name.endswith("_M"):  # The policy is trained symmetric: mirrors add nothing
        print(frax_dir / f"{name}.npz")
