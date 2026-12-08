"""Universe 25 enclosure as a 2.5D node graph.

Floor: G x G tiles (G=12, ~21 cm each). The 44 perimeter tiles belong to the
16 wall cells (each cell = 3 tiles along its wall, 4 cells per wall). Inner
tiles are open floor; the middle ones are where withdrawn mice pool.

Each cell has 4 vertical tunnels x 4 nest boxes (levels 0..3, 8 in apart),
1 food hopper and 1 water platform (4 bottles), as in Calhoun (1973).

Node ids:
  0 .. G*G-1           floor tiles
  BOX0 .. BOX0+255     nest boxes  (cell*16 + tunnel*4 + level)
  HOP0 .. HOP0+15      food hoppers
  WAT0 .. WAT0+15      water platforms
"""
import numpy as np

G = 12
N_CELLS = 16
TUNNELS = 4
LEVELS = 4
BOX0 = G * G
N_BOXES = N_CELLS * TUNNELS * LEVELS
HOP0 = BOX0 + N_BOXES
WAT0 = HOP0 + N_CELLS
N_NODES = WAT0 + N_CELLS

T_FLOOR, T_BOX, T_HOP, T_WAT = 0, 1, 2, 3

TILE_M = 2.57 / G


def _perimeter_tiles_of_cell(c):
    """Return the 3 floor tiles (x, y) along the wall of cell c."""
    wall, seg = divmod(c, 4)
    # walk the perimeter: wall 0 = south (y=0), 1 = east (x=G-1),
    # 2 = north (y=G-1), 3 = west (x=0); each wall has 12 tiles, corner tiles
    # shared -> use the 11 tiles after the corner, cell gets 3 (4 cells * 3 = 12;
    # last tile of a wall is the next wall's corner, so we use indices 0..11 of
    # an 11-step walk with the corner counted once per wall).
    tiles = []
    for k in range(3):
        i = seg * 3 + k  # 0..11
        if wall == 0:
            x, y = min(i, G - 1), 0
        elif wall == 1:
            x, y = G - 1, min(i, G - 1)
        elif wall == 2:
            x, y = G - 1 - min(i, G - 1), G - 1
        else:
            x, y = 0, G - 1 - min(i, G - 1)
        tiles.append((x, y))
    return tiles


def build_world():
    node_type = np.zeros(N_NODES, np.int8)
    node_cell = -np.ones(N_NODES, np.int16)
    node_level = -np.ones(N_NODES, np.int8)
    comfort = np.zeros(N_NODES, np.float64)
    hardcap = np.zeros(N_NODES, np.int32)
    # positions for later replay export (metres, z up)
    pos = np.zeros((N_NODES, 3), np.float64)

    # floor
    for y in range(G):
        for x in range(G):
            n = y * G + x
            node_type[n] = T_FLOOR
            comfort[n] = 6.0
            hardcap[n] = 100000
            pos[n] = ((x + 0.5) * TILE_M, (y + 0.5) * TILE_M, 0.0)

    cell_tiles = np.zeros((N_CELLS, 3), np.int32)
    cell_boxes = np.zeros((N_CELLS, TUNNELS * LEVELS), np.int32)
    cell_hop = np.zeros(N_CELLS, np.int32)
    cell_wat = np.zeros(N_CELLS, np.int32)

    seen = set()
    for c in range(N_CELLS):
        tiles = _perimeter_tiles_of_cell(c)
        for k, (x, y) in enumerate(tiles):
            n = y * G + x
            cell_tiles[c, k] = n
            if n not in seen:
                node_cell[n] = c
                seen.add(n)
        mid = cell_tiles[c, 1]
        for t in range(TUNNELS):
            for lv in range(LEVELS):
                b = BOX0 + c * 16 + t * 4 + lv
                cell_boxes[c, t * 4 + lv] = b
                node_type[b] = T_BOX
                node_cell[b] = c
                node_level[b] = lv
                comfort[b] = 15.0          # Calhoun: ~15 mice per box
                hardcap[b] = 30
                base = pos[cell_tiles[c, min(2, t * 3 // 4)]].copy()
                base[2] = 0.20 + 0.203 * lv  # boxes 8 in apart
                pos[b] = base
        h = HOP0 + c
        node_type[h] = T_HOP
        node_cell[h] = c
        comfort[h] = 25.0
        hardcap[h] = 25                    # 25 mice can feed at once
        pos[h] = pos[mid] + np.array([0, 0, 0.6])
        w = WAT0 + c
        node_type[w] = T_WAT
        node_cell[w] = c
        comfort[w] = 8.0
        hardcap[w] = 8                     # 4 bottles x 2 mice
        pos[w] = pos[mid] + np.array([0, 0, 0.3])

    # inner floor tiles and the central "pool" tiles
    inner = [y * G + x for y in range(1, G - 1) for x in range(1, G - 1)]
    pool = [y * G + x for y in range(3, G - 3) for x in range(3, G - 3)]

    return dict(
        node_type=node_type, node_cell=node_cell, node_level=node_level,
        comfort=comfort, hardcap=hardcap, pos=pos,
        cell_tiles=cell_tiles, cell_boxes=cell_boxes,
        cell_hop=HOP0 + np.arange(N_CELLS, dtype=np.int32),
        cell_wat=WAT0 + np.arange(N_CELLS, dtype=np.int32),
        inner=np.array(inner, np.int32), pool=np.array(pool, np.int32),
    )
