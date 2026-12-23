"""Shared constants for the isolated T-footprint simulator and the geometry probes."""
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from shapely.geometry import Polygon, box

from examples.collect_sr_data import _SyntheticMovingWorld
from scale_free_nav import DimensionlessDrive, PolygonFootprint, viability_field
from scale_free_nav.p03_main.core import ROOT, checksum, init, inputs
from scale_free_nav.p03_main.evaluate import model_file, policy

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
CKPT = model_file("C", 101, 86)
WEIGHT = "451b846b20cb948814e1c8f9a006e1c3b5cb21028180b09608b6bb245fa0e7f1"
DRIVE = DimensionlessDrive(1.2, 1.3, 1.5, 2.4, 0.16, 0.12)
DT = 0.15
LIMIT = 80
GOAL_RADIUS = 0.30
CLEAR = 0.025
BEAMS = 32
RANGE = 6.0
HALF_BOX = 6.2
GRID = dict(grid_size=11, horizon=0.8, steps_per_phase=12, terminal_hold=0.5,
            min_linear_command=-1.0, backup_model="full")
RING = [(-.5, -.3), (-.3, -.3), (-.3, -.2), (.5, -.2),
        (.5, .2), (-.3, .2), (-.3, .3), (-.5, .3)]
BODIES = {"R": box(-.5, -.2, .5, .2), "T": Polygon(RING), "B": box(-.5, -.3, .5, .3)}
FOOT = {key: PolygonFootprint(g) for key, g in BODIES.items()}
WIDTH = {"R": .4, "T": .6, "B": .6}
GROUPS = {"G1": "RR", "G2": "TT", "G3": "BB", "G4": "TB", "G5": "BT"}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return sha256(canonical(obj).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, obj, *, pretty=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    text = json.dumps(obj, indent=2, allow_nan=False) if pretty else canonical(obj)
    tmp.write_text(text + "\n")
    tmp.replace(path)


def load_c():
    assert __debug__
    init()
    lock = read(ROOT / "weight_lock.json")
    assert checksum(CKPT) == WEIGHT == lock["weights"]["C101_86"]
    assert checksum(ROOT / "freeze.json") == lock["freeze"]
    sources = read(ROOT / "freeze.json")["sources"]
    assert len(sources) == 217
    assert all(checksum(Path(name)) == value for name, value in sources.items())
    net = policy(CKPT)
    assert net.rep == "C"
    return net.eval()


def scan(scene, state, t):
    # Same point and velocity conventions as P0-3. Only visible points are fed to C.
    disks = np.asarray(scene["disks"], float).reshape(-1, 5)
    world = SimpleNamespace(state=state, goal=np.asarray(scene["goal"]),
                            obs_p=disks[:, :2] + t * disks[:, 3:5],
                            obs_r=disks[:, 2], obs_v=disks[:, 3:5],
                            half_box=HALF_BOX, safety=CLEAR)
    return _SyntheticMovingWorld.scan(world, BEAMS, RANGE)


def encode(nav, assumed, prev):
    x, vertices, aux = inputs("C", DRIVE, FOOT[assumed], nav, WIDTH[assumed], DT, prev, -1.)
    assert vertices is None and x.shape == (4, 11, 11)
    assert np.isfinite(x).all() and np.isfinite(aux).all()
    return x, aux


def field(nav, shape):
    return viability_field(DRIVE, FOOT[shape], nav, **GRID)


def act(net, x, aux):
    u = net.propose_chunk(x, aux, min_linear_command=-1.)[0][0]
    assert np.isfinite(u).all() and np.max(abs(u)) <= 1.
    return u
