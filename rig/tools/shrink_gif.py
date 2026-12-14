"""Shrink an existing GIF for the README: crop a time window, resize, drop frames, reduce colours to a budget.

  python rig/tools/shrink_gif.py IN.gif OUT.gif [--start S] [--seconds N] [--fps F] [--width W] [--label TEXT] [--budget-mb B]
"""
import argparse
import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageSequence


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src"); p.add_argument("out")
    p.add_argument("--start", type=float, default=0.); p.add_argument("--seconds", type=float, default=6.)
    p.add_argument("--fps", type=float, default=10.); p.add_argument("--width", type=int, default=360)
    p.add_argument("--label", default=""); p.add_argument("--budget-mb", type=float, default=1.2)
    a = p.parse_args()
    src = Image.open(a.src)
    clock, next_t, frames = 0., a.start, []
    for frame in ImageSequence.Iterator(src):
        dur = (frame.info.get("duration") or 40) / 1000.
        if clock >= next_t and clock < a.start + a.seconds:
            im = frame.convert("RGB")
            h = round(im.height * a.width / im.width)
            im = im.resize((a.width, h), Image.Resampling.LANCZOS)
            if a.label:
                ImageDraw.Draw(im).text((6, im.height - 16), a.label, fill="white")
            frames.append(im)
            next_t += 1. / a.fps
        clock += dur
    for colors in (128, 96, 64, 48, 32, 24):
        pal = [f.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
        buf = io.BytesIO()
        pal[0].save(buf, format="GIF", save_all=True, append_images=pal[1:], duration=round(1000 / a.fps),
                    loop=0, optimize=True)
        if buf.tell() <= a.budget_mb * 1e6 or colors == 24:
            break
    Path(a.out).write_bytes(buf.getvalue())
    print(f"{a.out}: {len(frames)} frames ({clock:.1f} s source), {colors} colours, {buf.tell() / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
