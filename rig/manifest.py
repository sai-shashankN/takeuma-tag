"""Write a manifest.json beside a promoted run (progress convention).

Records the exact command and working directory, determinism, Python/MuJoCo/NumPy versions, timestep, the
grip model, and SHA-256 hashes of the scripts, the model and every input/output file named, so a replay can be
checked against what was promoted.

    python rig/manifest.py --id lift-replant-tiltgrip-01 --status "clean replant, gate not met (24 ms)" \
        --command "python rig/pole_lift.py run ..." --inputs a.json b.json --outputs c.gif c.json \
        --out rig/walking/pole-lift/lift-replant-tiltgrip-01.manifest.json
"""

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import mujoco
import numpy as np

RIG = Path(__file__).resolve().parent
SCRIPTS = ["standing_reset.py", "standing_lqr.py", "grip.py", "weight_transfer.py", "pole_lift.py", "tvlqr_lift.py",
           "single_support.py", "one_stilt.py", "ilqr_lift.py", "takeuma_standing.xml"]


def digest(path):
    path = Path(path)
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--id", required=True, help="immutable checkpoint id, also used in the GIF/report names")
    parser.add_argument("--status", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--inputs", nargs="*", default=[])
    parser.add_argument("--outputs", nargs="*", default=[])
    parser.add_argument("--controller", help="controller JSON whose twist_grip settings to record")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    grip = None
    if args.controller:
        grip = json.loads(Path(args.controller).read_text(encoding="utf-8-sig")).get("twist_grip")
    model = mujoco.MjModel.from_xml_path(str(RIG / "takeuma_standing.xml"))
    manifest = {
        "id": args.id, "status": args.status, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": args.command, "working_directory": str(Path.cwd()), "seed": "deterministic",
        "python": sys.version.split()[0], "mujoco": mujoco.__version__, "numpy": np.__version__,
        "platform": platform.platform(), "timestep_s": model.opt.timestep, "control_period_s": 6 * model.opt.timestep,
        "grip": grip,
        "scripts": {name: digest(RIG / name) for name in SCRIPTS},
        "inputs": {p: digest(p) for p in args.inputs}, "outputs": {p: digest(p) for p in args.outputs},
        "git_commit": None,
    }
    args.out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
