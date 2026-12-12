"""Replay official DynaBARN PoseAnimation waypoints and exact planar solids."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np

from . import _barn_world as barn
from ._pose_keyframes import keyframes

GENERATOR_COMMIT = "791d977935f47b3ae5fc265a7d64e806337d7141"
GENERATOR_SHA = "6d1fa81f4940ff55960954ad1bd8e0dd7508b7f61485173368e7c9532f984b81"
RELEASE_COMMIT = barn.SDF_COMMIT
RELEASE_SHA = barn.ARCHIVE_SHA256
START = np.array([11., 0., 3.14])
GOAL = np.array([-9., 0., 3.14])
TIME_LIMIT = 60.
HOLD_TICKS = round(barn.DT / barn.SUBSTEP)
MAX_TICKS = round(TIME_LIMIT / barn.SUBSTEP)
STRATA = {label: tuple(base + offset for offset in (2, 6, 10, 14, 18))
          for label, base in (("Easy", 0), ("Medium", 20), ("Hard", 40))}
WORLDS = tuple(index for group in STRATA.values() for index in group)
SMOKE = tuple(group[2] for group in STRATA.values())
TAGS = ("easy", "medium", "hard")
BODY = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]]) * barn.HALFS
GUIDE_S = np.linspace(0., 20., 201)
GUIDE = START + (GOAL - START) * (GUIDE_S[:, None] / GUIDE_S[-1])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extent_distance(delta, half):
    edge = np.abs(delta) - half
    return np.hypot(*np.moveaxis(np.maximum(edge, 0.), -1, 0))


def point_body_sdf(poses, points):
    """Exact signed point-to-ego-rectangle distance for a list of time states."""
    delta = points - poses[:, None, :2]
    yaw = poses[:, 2, None]
    c, s = np.cos(yaw), np.sin(yaw)
    edge = np.abs(np.stack((c*delta[..., 0] + s*delta[..., 1],
                            -s*delta[..., 0] + c*delta[..., 1]), axis=-1)) - barn.HALFS
    return np.hypot(*np.moveaxis(np.maximum(edge, 0.), -1, 0)) + np.minimum(edge.max(axis=-1), 0.)


@dataclass(frozen=True)
class Track:
    """Catmull–Rom cubic spatial segment scaled by each official time interval."""

    frames: np.ndarray
    knots: np.ndarray
    coefficients: np.ndarray
    period: int
    position: np.ndarray
    velocity: np.ndarray
    left_at_end: np.ndarray
    speed_bound: np.ndarray
    acceleration_bound: np.ndarray
    jump_position_at_end: np.ndarray
    jump_velocity_at_end: np.ndarray

    def at_ticks(self, ticks):
        phase = np.mod(ticks, self.period)
        k = np.searchsorted(self.knots, phase, side="right") - 1
        u = (phase - self.knots[k]) / np.diff(self.knots)[k]
        c3, c2, c1, c0 = np.moveaxis(self.coefficients[k], 1, 0)
        u = u[:, None]
        return ((c3*u + c2)*u + c1)*u + c0


@lru_cache(maxsize=None)
def read_track(plugin):
    frames = np.asarray(keyframes(plugin), dtype=float)
    knots = np.rint(frames[:, 0] / barn.SUBSTEP).astype(int)
    duration_ticks = np.diff(knots)
    assert np.allclose(knots*barn.SUBSTEP, frames[:, 0], atol=1e-12, rtol=0.)
    assert knots[0] == 0 and np.all(duration_ticks > 0), plugin
    xy = frames[:, 1:]
    closed = bool(np.all(np.abs(xy[0]-xy[-1]) <= 1e-6))
    tangent = .5 * np.vstack((xy[1]-xy[0], xy[2:]-xy[:-2], xy[-1]-xy[-2]))
    if closed:
        tangent[[0,-1]] = .5 * (xy[1]-xy[-2])
    delta = np.diff(xy, axis=0)
    coefficient = np.stack((-2.*delta + tangent[:-1] + tangent[1:],
                            3.*delta - 2.*tangent[:-1] - tangent[1:],
                            tangent[:-1], xy[:-1]), axis=1)

    # Official knots all lie on the 10 ms grid, so each of these open cells
    # has a single smooth polynomial. Use both limits at the loop boundary.
    ticks = np.arange(knots[-1])
    segment = np.searchsorted(knots, ticks, side="right") - 1
    u0 = ((ticks-knots[segment])/duration_ticks[segment])[:, None]
    u1 = u0 + (1./duration_ticks[segment])[:, None]
    h = (duration_ticks[segment] * barn.SUBSTEP)[:, None]
    c3, c2, c1, c0 = np.moveaxis(coefficient[segment], 1, 0)

    def point(u):
        return ((c3*u + c2)*u + c1)*u + c0

    def velocity(u):
        return ((3.*c3*u + 2.*c2)*u + c1)/h

    def acceleration(u):
        return (6.*c3*u + 2.*c2)/h**2

    position, left = point(u0), point(u1)
    right_velocity, left_velocity = velocity(u0), velocity(u1)
    velocity_bound = np.maximum(np.linalg.norm(right_velocity, axis=-1),
                                np.linalg.norm(left_velocity, axis=-1))
    accel_bound = np.maximum(np.linalg.norm(acceleration(u0), axis=-1),
                             np.linalg.norm(acceleration(u1), axis=-1))
    for k, (cubic, quadratic, linear, _) in enumerate(coefficient):
        normalized_velocity = np.stack([linear, 2.*quadratic, 3.*cubic])
        accel = np.stack([2.*quadratic, 6.*cubic])
        critical = sum(np.convolve(normalized_velocity[:, axis], accel[:, axis]) for axis in range(2))
        for root in np.polynomial.polynomial.polyroots(critical):
            if abs(root.imag) <= 1e-10 and 0. < root.real < 1.:
                u = root.real
                cell = knots[k] + min(duration_ticks[k]-1, int(u*duration_ticks[k]))
                speed = np.linalg.norm((3.*cubic*u*u + 2.*quadratic*u + linear)
                                       / (duration_ticks[k]*barn.SUBSTEP))
                velocity_bound[cell] = max(velocity_bound[cell], speed)
    delta_p = np.linalg.norm(np.roll(position, -1, axis=0)-left, axis=-1)
    delta_v = np.linalg.norm(np.roll(right_velocity, -1, axis=0)-left_velocity, axis=-1)
    delta_p[delta_p < 1e-11] = 0.
    delta_v[delta_v < 1e-11] = 0.
    assert np.count_nonzero(delta_p) == int(not closed)
    return Track(frames, knots, coefficient, int(knots[-1]), position, right_velocity, left,
                 velocity_bound+1e-9, accel_bound+1e-9, delta_p, delta_v)


@dataclass(frozen=True)
class World:
    index: int
    source: Path
    wall_names: tuple
    wall_centers: np.ndarray
    wall_half: np.ndarray
    names: tuple
    plugins: tuple
    tracks: tuple
    radii: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    left_at_end: np.ndarray
    regular_speed_bound: np.ndarray
    accel_bound: np.ndarray
    surrogate_speed_bound: np.ndarray
    tube_radius: np.ndarray
    position_jump: np.ndarray
    velocity_jump: np.ndarray
    signature: tuple

    @property
    def navigation_path(self):
        return GUIDE

    @property
    def obstacle_names(self):
        return (*self.wall_names, *self.names)

    def guidance(self, pose):
        near = min(len(GUIDE)-1, max(0, int(np.floor((START[0]-pose[0])*10. + .5))))
        target = min(near+round(barn.LOOKAHEAD/barn.PATH_SPACING), len(GUIDE)-1)
        return GUIDE[target], near, GUIDE_S[near], GUIDE_S[target]

    def scan(self, pose, step, fov_half):
        tick = step * HOLD_TICKS
        angles = pose[2] + np.linspace(-fov_half, fov_half, barn.BEAM_COUNT)
        directions = np.column_stack([np.cos(angles), np.sin(angles)])
        origin = pose[:2] + barn.rotation(pose[2]) @ barn.SENSOR_OFFSET
        delta = self.positions[tick] - origin
        along = directions @ delta.T
        radicand = self.radii**2 - (np.sum(delta**2, axis=-1) - along**2)
        half_chord = np.sqrt(np.maximum(radicand, 0.))
        entry, leave = along-half_chord, along+half_chord
        circle = np.where((radicand >= 0.) & (leave >= 0.), np.where(entry >= 0., entry, leave), np.inf)
        # Axis-aligned solid-wall ray/slab intersections.
        limits = self.wall_centers - origin
        with np.errstate(divide="ignore", invalid="ignore"):
            left = (limits-self.wall_half)[None] / directions[:, None, :]
            right = (limits+self.wall_half)[None] / directions[:, None, :]
        entry, leave = np.minimum(left, right).max(axis=-1), np.maximum(left, right).min(axis=-1)
        wall = np.where((leave >= entry) & (leave >= 0.), np.where(entry >= 0., entry, leave), np.inf)
        distances = np.column_stack([wall, circle])
        entities = distances.argmin(axis=1)
        depth = distances[np.arange(barn.BEAM_COUNT), entities]
        valid = (depth >= barn.MIN_RANGE) & (depth < barn.MAX_RANGE)
        points = np.zeros((barn.BEAM_COUNT, 2))
        points[valid] = origin + depth[valid, None] * directions[valid]
        return points, valid, np.where(valid, entities, -1)

    def wall_gaps(self, poses):
        yaw = poses[:, 2]
        c, s = np.cos(yaw), np.sin(yaw)
        wall_local_x, wall_local_y = self.wall_half.T
        abs_c, abs_s = np.abs(c[:, None]), np.abs(s[:, None])
        delta = poses[:, None, :2] - self.wall_centers
        ego_span = np.stack([abs_c*barn.HALFS[0] + abs_s*barn.HALFS[1],
                             abs_s*barn.HALFS[0] + abs_c*barn.HALFS[1]], axis=-1)
        world_sep = np.abs(delta) - ego_span - self.wall_half
        x, y = delta[..., 0], delta[..., 1]
        projected = np.stack([c[:, None]*x + s[:, None]*y, -s[:, None]*x + c[:, None]*y], axis=-1)
        wall_span = np.stack([abs_c*wall_local_x+abs_s*wall_local_y,
                              abs_s*wall_local_x+abs_c*wall_local_y], axis=-1)
        local_sep = np.abs(projected) - wall_span - barn.HALFS
        separation = np.maximum(world_sep.max(axis=-1), local_sep.max(axis=-1))
        ego_from_wall = np.stack([c[:, None]*BODY[:, 0] - s[:, None]*BODY[:, 1],
                                   s[:, None]*BODY[:, 0] + c[:, None]*BODY[:, 1]], axis=-1)
        from_body = extent_distance(delta[:, :, None, :] + ego_from_wall[:, None, :, :],
                                    self.wall_half[:, None, :]).min(axis=-1)
        wall_signs = np.sign(BODY)
        wall_vertices = -delta[:, :, None, :] + self.wall_half[:, None, :]*wall_signs
        wx, wy = wall_vertices[..., 0], wall_vertices[..., 1]
        wall_in_body = np.stack([c[:, None, None]*wx + s[:, None, None]*wy,
                                 -s[:, None, None]*wx + c[:, None, None]*wy], axis=-1)
        from_wall = extent_distance(wall_in_body, barn.HALFS).min(axis=-1)
        return np.where(separation <= 0., separation, np.minimum(from_body, from_wall))

    def pair_gaps(self, poses, centers):
        cyl_signed = point_body_sdf(poses, centers)
        # Euclidean distance to the solid rectangle minus cylinder radius (contact iff <= 0).
        return np.column_stack((self.wall_gaps(poses), np.maximum(cyl_signed, 0.) - self.radii))

    def at_ticks(self, ticks):
        return np.stack([track.at_ticks(ticks) for track in self.tracks], axis=1)


def read_sdf(release, index):
    world_file = release/"jackal_helper"/"worlds"/"DynaBARN"/f"world_{index}.world"
    original = world_file.read_text()
    # The published wall tags contain an unquoted empty attribute and stray slash.
    # Only repair XML syntax for the parser; keep the released file and its hash.
    xml = original.replace("<pose frame=>", "<pose frame=''>").replace("</static>\\", "</static>")
    root = ET.fromstring(xml).find("world")
    assert {x.findtext("uri") for x in root.findall("include")} == {"model://sun", "model://ground_plane"}
    walls, centers, sizes = [], [], []
    names, plugins, radii = [], [], []
    for model in root.findall("model"):
        name = model.get("name")
        plugin = model.find("plugin")
        collision = model.find("link/collision")
        assert len(model.findall("link/collision")) == 1
        for tag in ("link/pose", "link/collision/pose"):
            assert model.find(tag) is None
        if plugin is None:
            assert model.findtext("static") == "1"
            x, y, _, roll, pitch, yaw = map(float, model.findtext("pose").split())
            lx, ly, _ = map(float, collision.findtext("geometry/box/size").split())
            assert roll == pitch == yaw == 0.
            walls.append(name)
            centers.append([x, y])
            sizes.append([lx/2., ly/2.])
        else:
            tag = TAGS[index//20]
            filename = plugin.get("filename")
            assert re.fullmatch(rf"{tag}libobs_\d+\.so", filename) and filename == name+".so"
            # Gazebo registers a static dynamics body, then PoseAnimation sets
            # its world pose directly. The plugin determines its motion.
            assert model.findtext("static") == "1"
            names.append(name)
            plugins.append(release/"jackal_helper"/"plugins"/filename)
            radii.append(float(collision.findtext("geometry/cylinder/radius")))
    assert len(walls) == 3 and len(names) == len(set(names)) and len(names) >= 5
    assert radii and all(r == .5 for r in radii)
    return world_file, tuple(walls), np.asarray(centers), np.asarray(sizes), tuple(names), tuple(plugins), np.asarray(radii)


def episode_motion(tracks):
    ticks = np.arange(MAX_TICKS + 1)
    phase = [ticks % track.period for track in tracks]
    positions = np.stack([track.position[q] for track, q in zip(tracks, phase)], axis=1)
    velocity = np.stack([track.velocity[q] for track, q in zip(tracks, phase)], axis=1)
    left = np.stack([track.left_at_end[q[:-1]] for track, q in zip(tracks, phase)], axis=1)
    substep_keys = ("speed_bound", "acceleration_bound", "jump_position_at_end", "jump_velocity_at_end")
    substep_arrays = [np.stack([getattr(track, key)[q[:-1]] for track, q in zip(tracks, phase)], axis=1)
                      .reshape(-1, HOLD_TICKS, len(tracks)) for key in substep_keys]
    speeds, acceleration, dpos, dvel = substep_arrays
    vmax, amax = speeds.max(axis=1), acceleration.max(axis=1)
    displacement_jumps, velocity_jumps = dpos.sum(axis=1), dvel.sum(axis=1)
    tail_times = (HOLD_TICKS - np.arange(1, HOLD_TICKS+1))*barn.SUBSTEP
    # Remove instantaneous position/velocity jumps to obtain a continuous
    # material-point surrogate sharing the current measured point and velocity.
    # Over the hold, the real point is inside this fixed-radius tube.
    tube = displacement_jumps + np.einsum("tkn,k->tn", dvel, tail_times)
    surrogate_vmax = vmax + velocity_jumps
    shape = (-1, HOLD_TICKS, len(tracks), 2)
    # Check the surrogate coverage and speed on every physical cell boundary.
    # The jump contribution formula also proves the same bounds between samples.
    assert np.isfinite(tube).all() and np.all(tube >= 0.) and np.all(vmax > 0.)
    assert np.all(np.linalg.norm(velocity[:-1].reshape(shape), axis=-1).max(axis=1) <= vmax+1e-8)
    return positions, velocity, left, vmax, amax, surrogate_vmax, tube, displacement_jumps, velocity_jumps


def load_world(release, index):
    inputs = read_sdf(release, index)
    tracks = tuple(read_track(plugin) for plugin in inputs[-2])
    motion = episode_motion(tracks)
    signature = []
    for begin in range(0, MAX_TICKS, HOLD_TICKS):
        finish = begin+HOLD_TICKS
        digest = hashlib.sha256()
        for slab in [motion[0][begin:finish+1], motion[1][begin:finish+1], motion[2][begin:finish],
                     *[field[begin//HOLD_TICKS] for field in motion[3:]]]:
            digest.update(np.ascontiguousarray(slab, dtype="<f8").tobytes())
        signature.append(digest.hexdigest())
    world = World(index, *inputs[:-1], tracks, inputs[-1], *motion, tuple(signature))
    assert world.pair_gaps(START[None], world.positions[:1]).min() > barn.CLEARANCE
    assert world.wall_gaps(GOAL[None]).min() > barn.CLEARANCE
    return world


def hold_result(world, k, pose, wire):
    step = k*HOLD_TICKS
    cell_times = np.linspace(0., barn.DT, HOLD_TICKS+1)
    trajectory = barn.transform_pose(pose, wire, cell_times)
    right_gaps = world.pair_gaps(trajectory, world.positions[step:step+HOLD_TICKS+1])
    left_gaps = world.pair_gaps(trajectory[1:], world.left_at_end[step:step+HOLD_TICKS])
    # Split at every 10 ms cell. A loop reset has two distinct endpoint poses,
    # and no interpolated solid between its left and right limits.
    gap = np.vstack([right_gaps, left_gaps])
    offsets = np.r_[cell_times,cell_times[1:]]
    at, entity = np.unravel_index(gap.argmin(), gap.shape)
    minimum, minimum_time = float(gap[at, entity]), float(offsets[at])
    collision_entity = int(entity) if minimum <= 0. else None
    a, b = right_gaps[:-1].min(axis=1), left_gaps.min(axis=1)
    begin, size = cell_times[:-1], np.diff(cell_times)
    speed = abs(wire[0]) + barn.BODY_RADIUS*abs(wire[1]) + world.regular_speed_bound[k].max()
    remaining = np.zeros(len(begin), dtype=bool)
    lower = np.zeros(len(begin))
    for _ in range(7):
        if collision_entity is not None:
            break
        lower = .5*(a+b-speed*size)
        remaining = (lower<minimum-.00025) | ((lower<=barn.CLEARANCE)&(minimum>=barn.CLEARANCE)) | (lower<=0.)
        if not remaining.any():
            break
        begin, size, a, b = begin[remaining], .5*size[remaining], a[remaining], b[remaining]
        middle = begin+size
        centers = world.at_ticks(step+middle/barn.SUBSTEP)
        new_gap = world.pair_gaps(barn.transform_pose(pose, wire, middle), centers)
        at, entity = np.unravel_index(new_gap.argmin(), new_gap.shape)
        if new_gap[at, entity] < minimum:
            minimum, minimum_time = float(new_gap[at, entity]), float(middle[at])
        if minimum <= 0.:
            collision_entity = int(entity)
            break
        mid_gap = new_gap.min(axis=1)
        begin, size, a, b = np.r_[begin,middle], np.r_[size,size], np.r_[a,mid_gap], np.r_[mid_gap,b]
    lower = .5*(a+b-speed*size)
    unresolved = collision_entity is None and bool(np.any(lower<=0.) or
                             (minimum>=barn.CLEARANCE and np.any(lower<barn.CLEARANCE)))
    return dict(gap_m=max(0.,minimum), signed_gap_m=minimum, min_gap_offset_s=minimum_time,
                entity=collision_entity, clearance_violation=minimum < barn.CLEARANCE,
                unresolved=unresolved, pose_end=trajectory[-1])
