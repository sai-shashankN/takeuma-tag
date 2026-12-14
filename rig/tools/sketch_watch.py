"""Screenshot -> annotate -> sketches/ pipeline for GNOME on Wayland.

GNOME's own screenshot UI (Print or Super+Shift+S) saves to ~/Pictures/Screenshots. This watcher copies each new
capture into the project's sketches/ folder and opens it in the Drawing app for arrows, circles and text.
Saving in Drawing (Ctrl+S) writes back into sketches/.
"""
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

SRC = Path.home() / "Pictures" / "Screenshots"
DST = Path(__file__).resolve().parents[2] / "sketches"


def main():
    SRC.mkdir(parents=True, exist_ok=True)
    DST.mkdir(exist_ok=True)
    seen = {p.name for p in SRC.glob("*.png")}
    while True:
        for p in sorted(SRC.glob("*.png"), key=lambda q: q.stat().st_mtime):
            if p.name in seen:
                continue
            seen.add(p.name)
            time.sleep(.5)                        # let GNOME finish writing the file
            out = DST / f"sketch-{datetime.now():%Y%m%d-%H%M%S}.png"
            shutil.copy2(p, out)
            subprocess.Popen(["drawing", str(out)], start_new_session=True)
        time.sleep(1)


if __name__ == "__main__":
    main()
