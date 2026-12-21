"""Runner graph and batched geometry for the approved maze."""
from collections import deque
import json
from pathlib import Path

import numpy as np
import torch

MAZE = Path(__file__).resolve().parents[2] / "maze"
MODEL = MAZE.parent / "takeuma_v4.2-maze.xml"
TUNNEL_ROW = 14
PORTAL_X = 27.0
PERIOD_X = 2 * PORTAL_X
DIRECTIONS = ((0, 1), (-1, 0), (0, -1), (1, 0))  # East, north, west, south.
VECTORS = ((1, 0), (0, 1), (-1, 0), (0, -1), (0, 0))
RAY_STEP = 0.25
RAY_RANGE = 12.
WINDOW = 9


class MazeGrid:
    def __init__(self, device="cpu"):
        meta = json.loads((MAZE / "maze.json").read_text())
        self.cols, self.rows = meta["cells"]
        self.cell = meta["cell_m"]
        self.half_x, self.half_y = np.array(meta["size_m"]) / 2
        self.tunnel_north = self.half_y - TUNNEL_ROW * self.cell
        self.tunnel_south = self.tunnel_north - self.cell
        rows = (MAZE / "layout.txt").read_text().splitlines()
        assert len(rows) == self.rows and all(len(row) == self.cols for row in rows)
        self.layout = rows

        def neighbours(cell):
            r, c = cell
            for d, (dr, dc) in enumerate(DIRECTIONS):
                rr, cc = r + dr, c + dc
                if rr == TUNNEL_ROW and dr == 0:
                    cc %= self.cols
                if 0 <= rr < self.rows and 0 <= cc < self.cols and rows[rr][cc] in ".@ ":
                    yield (rr, cc), d

        start = tuple(self.rc(np.array(meta["runner_start"][0])))
        reachable = {start}
        queue = deque([start])
        while queue:
            for target, _ in neighbours(queue.popleft()):
                if target not in reachable:
                    reachable.add(target)
                    queue.append(target)

        self.cells = sorted(reachable)
        self.node = {cell: i for i, cell in enumerate(self.cells)}
        size = len(self.cells)
        self.centres = self.xy(np.array(self.cells)).astype(np.float32)
        self.edges = [[(self.node[target], d) for target, d in neighbours(cell)] for cell in self.cells]
        self.distance = np.full((size, size), np.inf, dtype=np.float32)
        self.first = np.full((size, size), 4, dtype=np.int8)
        for source in range(size):
            self.distance[source, source] = 0
            queue = deque([source])
            while queue:
                here = queue.popleft()
                for target, direction in self.edges[here]:
                    if np.isinf(self.distance[source, target]):
                        self.distance[source, target] = self.distance[source, here] + self.cell
                        self.first[source, target] = direction if source == here else self.first[source, here]
                        queue.append(target)

        self.point_nodes = np.array([self.node[p["r"], p["c"]] for p in meta["points"]])
        self.point_xy = self.centres[self.point_nodes]
        np.testing.assert_array_equal(self.point_xy, [p["xy"] for p in meta["points"]])
        self.point_count = len(self.point_nodes)
        self.point_distance = self.distance[:, self.point_nodes]
        self.headings = np.full((size, 4), np.nan, dtype=np.float32)
        for index, edges in enumerate(self.edges):
            self.headings[index, :len(edges)] = [d * np.pi / 2 for _, d in edges]
        self.degree = np.isfinite(self.headings).sum(axis=-1)

        self.device = torch.device(device)
        table = np.full((self.rows, self.cols), -1, dtype=np.int64)
        for (r, c), index in self.node.items():
            table[r, c] = index
        all_rc = np.moveaxis(np.indices(table.shape), 0, -1)
        fallback = ((self.xy(all_rc)[..., None, :] - self.centres) ** 2).sum(-1).argmin(-1)
        fallback = np.where(table >= 0, table, fallback)
        point_by_node = np.full(size, self.point_count)
        point_by_node[self.point_nodes] = np.arange(self.point_count)

        self.cell_nodes = self.tensor(table, torch.long)
        self.fallback = self.tensor(fallback, torch.long)
        self.point_by_node = self.tensor(point_by_node, torch.long)
        self.point_xy_t = self.tensor(self.point_xy)
        self.centres_t = self.tensor(self.centres)
        self.distances_t = self.tensor(self.point_distance)
        self.first_t = self.tensor(self.first[:, self.point_nodes], torch.long)
        self.vectors = self.tensor(VECTORS)
        self.wall_cells = self.tensor([[char in "#-" for char in row] for row in rows], torch.bool)
        self.portal_cells = self.tensor([[r == TUNNEL_ROW and c in (0, self.cols - 1)
                                         for c in range(self.cols)] for r in range(self.rows)], torch.bool)
        window = torch.arange(-(WINDOW // 2), WINDOW // 2 + 1, device=self.device)
        self.window = torch.stack(torch.meshgrid(window, window, indexing="ij"), dim=-1)
        mid = WINDOW // 2
        self.nearby = self.window[mid - 1:mid + 2, mid - 1:mid + 2].reshape(-1, 2)
        self.ray_dist = torch.arange(0, RAY_RANGE + RAY_STEP, RAY_STEP, device=self.device)
        self.ray_angles = torch.arange(16, device=self.device) * (2 * np.pi / 16)

    def tensor(self, values, dtype=torch.float32):
        return torch.as_tensor(values, dtype=dtype, device=self.device)

    def rc(self, xy):
        """Convert physical positions to unbounded row/column coordinates."""
        x, y = xy[..., 0], xy[..., 1]
        r, c = (self.half_y - y) / self.cell, (x + self.half_x) / self.cell
        if torch.is_tensor(xy):
            return torch.stack((r.floor().long(), c.floor().long()), dim=-1)
        return np.floor(np.stack((r, c), axis=-1)).astype(int)

    def xy(self, rc):
        r, c = rc[..., 0], rc[..., 1]
        x, y = (c + .5) * self.cell - self.half_x, self.half_y - (r + .5) * self.cell
        return torch.stack((x, y), dim=-1) if torch.is_tensor(rc) else np.stack((x, y), axis=-1)

    def cell_index(self, rc, *, wrap_tunnel=True):
        r, c = rc.unbind(-1)
        if wrap_tunnel:
            c = torch.where(r == TUNNEL_ROW, c.remainder(self.cols), c)
        inside = (r >= 0) & (r < self.rows) & (c >= 0) & (c < self.cols)
        return r.clamp(0, self.rows - 1), c.clamp(0, self.cols - 1), inside

    def nodes_at(self, rc, *, wrap_tunnel=True):
        r, c, inside = self.cell_index(rc, wrap_tunnel=wrap_tunnel)
        return self.cell_nodes[r, c].masked_fill(~inside, -1)

    def rider_cells(self, xy):
        rc = self.rc(xy)
        r, c, _ = self.cell_index(rc)
        nodes = self.fallback[r, c]
        return rc, nodes, xy - self.centres_t[nodes]

    def window_obs(self, rc, live):
        cells = rc[:, None, None] + self.window
        r, c, inside = self.cell_index(cells)
        nodes = self.cell_nodes[r, c].masked_fill(~inside, -1)
        wall = nodes < 0
        point = self.point_by_node[nodes.clamp_min(0)].masked_fill(wall, self.point_count)
        active = live.gather(1, point.flatten(1).clamp_max(self.point_count - 1)).reshape_as(point)
        return torch.stack((wall, active & (point != self.point_count), inside & self.portal_cells[r, c]),
                           dim=1).flatten(1)

    def rays(self, xy, heading):
        angle = heading[:, None] + self.ray_angles
        dx, dy = angle.cos(), angle.sin()
        xy_ray = xy[:, None, None] + torch.stack((dx, dy), dim=-1)[:, :, None] * self.ray_dist[None, None, :, None]
        # Translate the remaining ray after it crosses a seam inside the tunnel. It can then
        # hit a wall just above or below the tunnel on the far side.
        seam = torch.where(dx < 0., -PORTAL_X, PORTAL_X)
        cross = (seam - xy[:, :1]) / torch.where(dx != 0., dx, 1.)
        cross_y = xy[:, 1:2] + cross * dy
        portal = (dx != 0.) & (cross >= 0.) & (cross_y <= self.tunnel_north) & (cross_y > self.tunnel_south)
        past = portal[..., None] & (self.ray_dist > cross[..., None])
        xy_ray[..., 0] -= dx.sign()[..., None] * PERIOD_X * past
        wall = self.nodes_at(self.rc(xy_ray), wrap_tunnel=False) < 0
        return torch.where(wall, self.ray_dist, RAY_RANGE).amin(-1) / RAY_RANGE

    def scrape(self, xy):
        cells = self.rc(xy)[:, None] + self.nearby
        r, c, inside = self.cell_index(cells, wrap_tunnel=False)
        offset = (xy[:, None] - self.xy(cells)).abs() - self.cell / 2
        outside_distance = offset.clamp_min(0.).norm(dim=-1)
        edge_distance = torch.where((offset <= 0.).all(-1), -offset.amax(-1), outside_distance)
        return ((edge_distance <= .35) & inside & self.wall_cells[r, c]).any(-1)

    def episodes(self, rng, n, k, cycle_s, *, limit_speed=0.6):
        live = np.zeros((n, self.point_count), dtype=bool)
        starts, yaw, limit = np.empty(n, int), np.empty(n, np.float32), np.empty(n, int)
        for i in range(n):
            if rng.random() < .6:
                points = rng.choice(self.point_count, k, replace=False)
            else:
                anchor = rng.integers(self.point_count)
                points = np.argsort(self.point_distance[self.point_nodes[anchor]], kind="stable")[:k]
            live[i, points] = True
            allowed = np.ones(len(self.cells), dtype=bool)
            allowed[self.point_nodes[points]] = False
            starts[i] = rng.choice(np.flatnonzero(allowed))
            yaw[i] = self.headings[starts[i], rng.integers(self.degree[starts[i]])]
            here, length = starts[i], 0.
            remaining = np.sort(points)
            for _ in range(k):
                distances = self.point_distance[here, remaining]
                nearest = distances.argmin()
                length += distances[nearest]
                here = self.point_nodes[remaining[nearest]]
                remaining = np.delete(remaining, nearest)
            limit[i] = np.ceil(1.5 * float(length) / (limit_speed * cycle_s)) + 10
        return self.centres[starts], yaw, live, limit
