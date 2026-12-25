"""Build the maze arena model from layout.txt: a copy of takeuma_v4.2-arena.xml with the open arena walls replaced.

Legend: '#' wall, '.' point, '@' big point (counts as a point for now), '-' chaser box floor, '--' in the box roof row
= box door (solid for the runner, open for the chaser), ' ' open floor. Row 0 is north (+y).
Usage: python build_maze.py [--cell 2.0] [--chaser].
The chaser variant writes only its XML, with non-colliding door geoms.
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RIG = HERE.parent
WALL_H = 0.5          # half height: 1 m walls
WALL_RGBA = ".55 .42 .28 1"
DOOR_RGBA = ".95 .55 .75 .6"


def load(path):
    rows = path.read_text().rstrip("\n").split("\n")
    width = max(len(r) for r in rows)
    return [r.ljust(width) for r in rows]


def rectangles(cells):
    """Greedy merge of a set of (r, c) cells into axis-aligned rectangles (r0, c0, r1, c1), inclusive."""
    left = set(cells)
    out = []
    for r, c in sorted(cells):
        if (r, c) not in left:
            continue
        c1 = c
        while (r, c1 + 1) in left:
            c1 += 1
        r1 = r
        while all((r1 + 1, k) in left for k in range(c, c1 + 1)):
            r1 += 1
        for i in range(r, r1 + 1):
            for k in range(c, c1 + 1):
                left.discard((i, k))
        out.append((r, c, r1, c1))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cell", type=float, default=2.0, help="metres per grid cell")
    p.add_argument("--layout", type=Path, default=HERE / "layout.txt")
    p.add_argument("--base", type=Path, default=RIG / "takeuma_v4.2-arena.xml")
    p.add_argument("--out", type=Path)
    p.add_argument("--chaser", action="store_true", help="write the maze with a visual-only door")
    a = p.parse_args()
    if a.out is None:
        a.out = RIG / ("takeuma_v4.2-maze-chaser.xml" if a.chaser else "takeuma_v4.2-maze.xml")
    if a.chaser and a.out.resolve() in {(RIG / "takeuma_v4.2-maze.xml").resolve(),
                                       (HERE / "maze.json").resolve()}:
        p.error("--chaser requires an output separate from the runner XML and metadata")
    rows = load(a.layout)
    n_r, n_c, s = len(rows), len(rows[0]), a.cell
    half_x, half_y = n_c * s / 2, n_r * s / 2

    def xy(r, c):
        return (c + .5) * s - half_x, half_y - (r + .5) * s

    walls = {(r, c) for r in range(n_r) for c in range(n_c) if rows[r][c] == "#"}
    door = [(r, c) for r in range(n_r) for c in range(n_c) if rows[r][c] == "-" and rows[r - 1][c] not in "#-"]
    geoms = []
    for i, (r0, c0, r1, c1) in enumerate(rectangles(walls)):
        x0, y0 = xy(r0, c0)
        x1, y1 = xy(r1, c1)
        geoms.append(f'    <geom name="maze_wall_{i}" type="box" pos="{(x0 + x1) / 2:.3f} {(y0 + y1) / 2:.3f} {WALL_H}" '
                     f'size="{(c1 - c0 + 1) * s / 2:.3f} {(r1 - r0 + 1) * s / 2:.3f} {WALL_H}" contype="1" '
                     f'conaffinity="14" rgba="{WALL_RGBA}" />')
    door_collisions = 'contype="0" conaffinity="0"' if a.chaser else 'contype="1" conaffinity="14"'
    for i, (r, c) in enumerate(door):
        x, y = xy(r, c)
        geoms.append(f'    <geom name="maze_door_{i}" type="box" pos="{x:.3f} {y:.3f} {WALL_H}" '
                     f'size="{s / 2:.3f} {s * .5:.3f} {WALL_H}" {door_collisions} rgba="{DOOR_RGBA}" />')
    # tunnel ends (row with open cells on both map edges) closed for now
    for r in range(n_r):
        for c in (0, n_c - 1):
            if rows[r][c] != "#" and rows[r][c] != " " or (rows[r][c] == " " and r > 0 and rows[r - 1][c] == "#"
                                                          and r + 1 < n_r and rows[r + 1][c] == "#"):
                x, y = xy(r, c)
                x += (-s / 2 - .1) if c == 0 else (s / 2 + .1)
                geoms.append(f'    <geom name="maze_tunnel_end_{r}_{c}" type="box" pos="{x:.3f} {y:.3f} {WALL_H}" '
                             f'size=".1 {s / 2:.3f} {WALL_H}" contype="1" conaffinity="14" rgba="{WALL_RGBA}" />')
    points = [dict(r=r, c=c, xy=xy(r, c), big=rows[r][c] == "@")
              for r in range(n_r) for c in range(n_c) if rows[r][c] in ".@"]
    box = [xy(r, c) for r in range(n_r) for c in range(n_c) if rows[r][c] == "-" and (r, c) not in door]
    # runner starts in the gap of point-free cells inside the lower corridors (row with "  " between points)
    runner_start = [xy(r, c) for r in range(n_r) for c in range(1, n_c - 1)
                    if rows[r][c] == " " and r > 0 and rows[r - 1][c] == "#" and rows[r + 1][c] == "#"
                    and (rows[r][c - 1] in ".@ " and rows[r][c + 1] in ".@ ") and rows[r].count(".") > 6]
    base = a.base.read_text().split("\n")
    out = []
    for line in base:
        if 'name="floor"' in line:
            line = line.replace('size="16.0 16.0 .1"', f'size="{half_x:.1f} {half_y:.1f} .1"')
        if 'name="wall_' in line or "tag arena: 32 x 32" in line:
            continue
        out.append(line)
        if 'name="floor"' in line:
            out.append(f"    <!-- maze arena from maze/layout.txt: {n_c} x {n_r} cells of {s:g} m = "
                       f"{2 * half_x:g} x {2 * half_y:g} m, 1 m walls -->")
            out += geoms
    a.out.write_text("\n".join(out))
    meta = dict(cell_m=s, cells=[n_c, n_r], size_m=[2 * half_x, 2 * half_y], points=points,
                chaser_box=box, door=[xy(r, c) for r, c in door], runner_start=runner_start,
                wall_geoms=len(geoms))
    if not a.chaser:
        (HERE / "maze.json").write_text(json.dumps(meta, indent=1))
    print(f"{a.out.name}: {2 * half_x:g} x {2 * half_y:g} m, {len(geoms)} wall geoms, {len(points)} points "
          f"({sum(p['big'] for p in points)} big), door cells {len(door)}, box cells {len(box)}, "
          f"runner start candidates {runner_start}")


if __name__ == "__main__":
    main()
