"""Read frozen data receipts, audit source frames and decode them independently."""

import hashlib
import pickle

import cv2
import numpy as np

from walllab.config.core import digest, inside, need, read
from walllab.config.settings import PHYSICAL as P


def pixels(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


class PhysionArrays(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in (
            "_reconstruct",
            "scalar",
        ):
            return getattr(np._core.multiarray, name)
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        if (module, name) == ("builtins", "bytes"):
            return bytes
        raise pickle.UnpicklingError(f"Rejected simulator metadata global: {module}.{name}")


def area(obj):
    """COCO compressed RLE area without materializing masks."""
    runs = []
    value = shift = 0
    for ch in obj["counts"]:
        b = ord(ch) - 48
        need(0 <= b < 64 and shift <= 35, "invalid mask encoding")
        value |= (b & 31) << shift
        shift += 5
        if b & 32:
            continue
        if b & 16:
            value -= 1 << shift
        if len(runs) > 2:
            value += runs[-2]
        need(value >= 0, "negative mask run")
        runs.append(value)
        value = shift = 0
    h, w = obj["size"]
    need(shift == 0 and sum(runs) == h * w, "invalid mask length")
    return sum(runs[1::2])


def decode(path, indices, fps):
    cv2.setNumThreads(1)
    handle = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        need(
            handle.isOpened() and abs(handle.get(cv2.CAP_PROP_FPS) - fps) < 0.001, f"video codec/FPS: {path}"
        )
        need(
            indices and min(indices) >= 0 and max(indices) < int(handle.get(cv2.CAP_PROP_FRAME_COUNT)),
            f"invalid source range: {path}",
        )
        frames = {}
        for n in range(max(indices) + 1):
            if n in indices:
                ok, image = handle.read()
                need(ok and image.shape == (*P["size"], 3), f"expected 256x256 RGB at frame {n}: {path}")
                frames[n] = np.ascontiguousarray(image[:, :, ::-1])
            else:
                need(handle.grab(), f"cannot advance to frame {n}: {path}")
        return frames
    finally:
        handle.release()


def audit(root, pair, clip, win):
    path = inside(root, clip["video"])
    need(path.name.endswith("_img.mp4"), "expected Physion RGB filename")
    stem = path.name[:-8]
    with path.with_name(stem + ".pkl").open("rb") as f:
        raw = PhysionArrays(f).load()
    static = raw["static"]
    frames = raw["frames"]
    target = int(static["target_id"])
    idx = list(map(int, static["object_ids"])).index(target)
    masks = read(path.with_name(stem + "_id.json"))
    reset = int(static["start_frame_of_the_clip"])
    cutoff = int(static["start_frame_for_prediction"])
    need((reset, cutoff) == (pair["reset"], clip["cutoff"]), f"unexpected cutoff/reset: {path}")
    events = []
    for n in range(reset):
        c = frames[f"{n:04d}"]["collisions"]
        if any(target in ids and state == b"enter" for ids, state in zip(c["object_ids"], c["states"])):
            events.append(n)
    t = pair["impact"]
    need(events and events[0] == t, f"first impact drift: {path}")
    need(
        not any(bool(frames[f"{n:04d}"]["labels"]["target_contacting_zone"]) for n in range(cutoff + 1)),
        f"pre-cut terminal contact: {path}",
    )
    result = {}
    for name, w in win.items():
        lo, hi = w["offsets"]
        early = list(range(t + lo, t + hi + 1))
        valid = 0 <= early[0] and early[-1] < reset and early[-1] <= cutoff
        reasons = [] if valid else ["outside early pre-cut segment"]
        if w.get("single_impact") and [n for n in events if n in early] != [t]:
            reasons.append("not exactly one first-impact entry")
        target_area = []
        if valid:
            for n in early:
                objs = [x for x in masks.get(f"{n:04d}", []) if int(x["idx"]) == idx]
                target_area.append(area(objs[0]) if len(objs) == 1 else 0)
            if min(target_area) < w.get("min_target_pixels", 20):
                reasons.append("target visibility below threshold")
        tail = w.get("archive_tail", False)
        ix = early + (pair["tail_indices"] if tail else [])
        if len(set(ix)) != len(ix) or ix != sorted(ix) or max(ix) > cutoff:
            reasons.append("overlapping, nonmonotonic or post-cutoff indices")
        result[name] = {
            "indices": ix,
            "source_events": [n for n in events if n in early],
            "min_target_pixels": min(target_area, default=0),
            "reasons": reasons,
        }
    return path, result


def mask(rows, k):
    ms = [x for x in rows if x["idx"] == k]
    if len(ms) != 1:
        return None
    m = ms[0]
    run = []
    part = 0
    shift = 0
    for ch in m["counts"]:
        v = ord(ch) - 48
        need(0 <= v < 64 and shift <= 35, "bad mask RLE")
        part |= (v & 31) << shift
        shift += 5
        if v & 32:
            continue
        if v & 16:
            part -= 1 << shift
        if len(run) > 2:
            part += run[-2]
        need(part >= 0, "bad mask run")
        run.append(part)
        part = shift = 0
    need(shift == 0 and sum(run) == np.prod(P["size"]) and m["size"] == P["size"], "bad mask dimensions")
    return np.repeat(np.arange(len(run)) % 2, run).reshape(tuple(P["size"]), order="F").astype(bool)


class Ineligible(ValueError):
    """A whole pair may fail a visibility gate. Integrity errors always abort."""


_CROPS = {}


def crop_schedule(path):
    """Per-pair source-coordinate crop boxes from a frozen, digest-checked JSON schedule."""
    if path not in _CROPS:
        from walllab.config.core import HOME

        obj = read(inside(HOME, path))
        need(
            isinstance(obj, dict)
            and set(obj) == {"format", "window", "crops", "sha256"}
            and obj["format"] == 1
            and isinstance(obj["window"], str)
            and isinstance(obj["crops"], dict),
            "invalid crop schedule",
        )
        crops = obj["crops"]
        need(obj["sha256"] == digest(crops), "crop schedule digest")
        for box in crops.values():
            need(
                isinstance(box, list)
                and len(box) == 4
                and all(type(n) is int for n in box)
                and 0 <= box[0] < box[2] <= 256
                and 0 <= box[1] < box[3] <= 256,
                "invalid scheduled crop box",
            )
        _CROPS[path] = crops
    return _CROPS[path]


def view_crop(src, view):
    if "crop_schedule" not in view:
        return view["crop"]
    crops = crop_schedule(view["crop_schedule"])
    pid = src.get("pair_id")
    need(pid in crops, f"missing scheduled crop for {pid}")
    return crops[pid]


def transform(rgb, view, interpolation, crop=None):
    x, y, u, b = (crop if crop is not None else view["crop"]) or (0, 0, *P["size"])
    out = rgb[:, y:b, x:u].copy()
    if view.get("mask"):
        # Masks are in source coordinates, before crop/resize.
        raw = rgb.copy()
        left, t, r, h = view["mask"]
        raw[:, t:h, left:r] = P["gray"]
        out = raw[:, y:b, x:u].copy()
    width, height = view["size"]
    if out.shape[1:3] != (height, width):
        mode = {"bicubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST}[
            interpolation
        ]
        out = np.stack([cv2.resize(f, (width, height), interpolation=mode) for f in out])
    return out


def native(root, clip):
    path = inside(root, clip["video"])
    stem = path.name.removesuffix("_img.mp4")
    with path.with_name(stem + ".pkl").open("rb") as f:
        raw = PhysionArrays(f).load()
    s = raw["static"]
    frames = raw["frames"]
    ids = list(map(int, s["object_ids"]))
    i = ids.index(s["target_id"])
    (w,) = [j for j, size in enumerate(s["scale"]) if np.allclose(size, [0.3, 5, 2])]
    t = clip["impact"]
    c = frames[f"{t:04d}"]["collisions"]
    need(
        any(
            set(p) == {ids[i], ids[w]} and state == b"enter" for p, state in zip(c["object_ids"], c["states"])
        ),
        "impact mismatch",
    )
    n = np.array(c["contacts"][0][0], float)
    n /= np.linalg.norm(n)
    anchors = dict(
        first_wall_collision=t,
        reset=int(s["start_frame_of_the_clip"]),
        cutoff=int(s["start_frame_for_prediction"]),
    )
    return dict(
        path=path,
        static=s,
        frames=frames,
        anchors=anchors,
        normal=n,
        target=i,
        wall=w,
        material=float(s["bounciness"][i]),
        masks=read(path.with_name(stem + "_id.json")),
        receipt=clip,
    )


def measure(src, task, k):
    t = src["anchors"]["first_wall_collision"]
    n = src["normal"]
    i, w = src["target"], src["wall"]

    def vector(frame, field):
        data = src["frames"][f"{frame:04d}"]["objects"][field].astype(float)
        return float((data[i] - data[w]) @ n)

    kind = task["measure"]
    if kind in (
        "wall_normal_distance",
        "normal_speed",
        "rebound_ratio",
        "reversal",
        "distance_delta",
        "distance_step_delta",
    ):
        need(abs(n[0]) > 0.99, "invalid wall normal for this measurement")
    if kind == "screen_x":
        return float(np.where(mask(src["masks"][f"{k:04d}"], i))[1].mean())
    if kind == "screen_x_delta":
        need(k + 3 <= src["anchors"]["cutoff"], "screen x delta beyond cutoff")

        def cx(frame):
            mm = mask(src["masks"][f"{frame:04d}"], i)
            need(mm is not None and mm.any(), "missing target mask for screen delta")
            return float(np.where(mm)[1].mean())

        return cx(k + 3) - cx(k)
    if kind in ("screen_x_past_delta", "screen_step_delta", "screen_span_delta"):
        need(k >= 4, "screen past delta before start")

        def cx2(frame):
            need(frame >= 0, "screen delta negative frame")
            mm = mask(src["masks"][f"{frame:04d}"], i)
            need(mm is not None and mm.any(), "missing target mask for screen motion")
            return float(np.where(mm)[1].mean())

        if kind == "screen_x_past_delta":
            return cx2(k) - cx2(k - 3)
        if kind == "screen_span_delta":
            need(k >= 23, "screen span delta needs 24 frames")
            return abs(cx2(k - 18) - cx2(k - 23)) - abs(cx2(k) - cx2(k - 5))
        need(k >= 11, "screen step delta needs 12 frames")
        return abs(cx2(k - 9) - cx2(k - 11)) - abs(cx2(k) - cx2(k - 2))
    if kind == "wall_normal_distance":
        return abs(vector(k, "center"))
    if kind == "distance_delta":
        need(k + 3 <= src["anchors"]["cutoff"], "distance delta beyond cutoff")
        return abs(vector(k + 3, "center")) - abs(vector(k, "center"))
    if kind == "distance_step_delta":
        need(k + 1 <= src["anchors"]["cutoff"], "distance step delta beyond cutoff")
        return abs(vector(k + 1, "center")) - abs(vector(k, "center"))
    if kind == "normal_speed":
        return abs(vector(k, "velocities"))
    if kind == "material":
        return src["material"]
    if kind == "rebound_ratio":
        return abs(vector(t, "velocities") / vector(t - 1, "velocities"))
    if kind == "reversal":
        return float(k >= t and vector(t, "velocities") * vector(t - 1, "velocities") < 0)
    if kind == "contact":
        return float(
            any(f["labels"]["target_contacting_zone"] for j, f in src["frames"].items() if int(j) > k)
        )
    raise ValueError("unknown measurement")


def horizontal_marker(center, radius):
    """Equal black disks at fixed height. Fractional translation preserves horizontal order."""
    need(radius + 1 <= center <= 254 - radius, "clipped horizontal marker")
    frame = np.full((*P["size"], 3), 255, np.uint8)
    x = int(np.floor(center))
    cv2.circle(frame, (x, 128), radius, (0, 0, 0), -1)
    return np.rint(frame * (1 - (center - x)) + np.roll(frame, 1, axis=1) * (center - x)).astype(np.uint8)


def render(src, window, view, interpolation, scene=None):
    if "schedule" in window:
        return scheduled(src, window["schedule"], view, interpolation)
    anchor = src["anchors"][window["anchor"]]
    lo, hi = window["offsets"]
    ix = list(range(anchor + lo, anchor + hi + 1, window["stride"]))
    end = src["anchors"]["cutoff"]
    need(0 <= ix[0] <= ix[-1] <= end, "source outside cutoff")
    if window["anchor"] == "first_wall_collision":
        need(ix[-1] < src["anchors"]["reset"], "impact view crosses reset")
    need(
        not any(src["frames"][f"{k:04d}"]["labels"]["target_contacting_zone"] for k in ix), "contact leakage"
    )
    if scene is not None:
        rendered = [render_mesh(src, k, scene) for k in ix]
        return np.stack([x for x, _ in rendered]), dict(
            indices=ix, path=src["receipt"]["video"], renders={str(k): r for k, (_, r) in zip(ix, rendered)}
        )
    frames = decode(src["path"], ix, window["fps"])
    raw = np.stack([frames[k] for k in ix])
    original = pixels(raw)
    if ix == src["receipt"].get("indices"):
        need(original == src["receipt"]["rgb_sha256"], "source RGB drift")
    crop = view_crop(src, view)
    x, y, r, b = crop or (0, 0, *P["size"])
    areas = []
    for k in ix:
        regions = src["masks"][f"{k:04d}"]
        target = mask(regions, src["target"])
        wall = mask(regions, src["wall"])
        if target is None or not target.any() or target[y:b, x:r].sum() != target.sum():
            raise Ineligible("missing or truncated target")
        if wall is None or not wall[y:b, x:r].any():
            raise Ineligible("missing wall")
        areas.append(int(wall[y:b, x:r].sum()))
    if "freeze_after" in view:
        last = ix.index(anchor + view["freeze_after"])
        raw[last + 1 :] = raw[last]
    edit_slots(raw, src, ix, view)
    rgb = transform(raw, view, interpolation, crop)
    if view.get("flip") == "horizontal":
        rgb = np.ascontiguousarray(rgb[:, :, ::-1])
    if view.get("reverse"):
        rgb = np.ascontiguousarray(rgb[::-1])
    return rgb, dict(indices=ix, source_sha=original, min_wall=min(areas), path=src["receipt"]["video"])


def edit_slots(raw, src, ix, view):
    if "hide_slots" in view:
        i, j = view["hide_slots"]
        need(j <= len(ix), "mask outside input")
        raw[i:j] = P["gray"]
    if "tile_mask" in view:
        for edit in src["receipt"]["edited_blocks"]:
            k = 2 * edit["block"]
            need(ix[k : k + 2] == edit["source_indices"], "mask source drift")
            grid = np.zeros((16, 16), dtype=bool)
            grid[tuple(np.asarray(edit[view["tile_mask"]]).T)] = True
            raw[k : k + 2, np.repeat(np.repeat(grid, 16, axis=0), 16, axis=1)] = P["gray"]


def scheduled(src, key, view, interpolation):
    """Assemble non-uniform source schedules with optional pinned cue overlays."""
    from walllab.config.core import HOME

    spec = src["receipt"]
    schedule = spec["schedules"][key]
    ix = schedule["indices"]
    need(
        ix == sorted(set(ix)) and 0 <= ix[0] and ix[-1] <= src["anchors"]["cutoff"], "invalid frame schedule"
    )
    need(
        not any(f["labels"]["target_contacting_zone"] for k, f in src["frames"].items() if int(k) <= ix[-1]),
        "pre-cut contact",
    )
    if "pinned" not in src:
        raw = np.load(HOME / spec["array"], allow_pickle=False)
        need(
            raw.shape == (len(spec["indices"]), *P["size"], 3)
            and raw.dtype == np.uint8
            and pixels(raw) == spec["rgb_sha256"],
            "pinned source mismatch",
        )
        src["pinned"] = dict(zip(spec["indices"], raw))
        src["decoded"] = {}
    cache = src["decoded"]
    pinned = {} if schedule.get("raw") else src["pinned"]
    missing = set(ix) - pinned.keys() - cache.keys()
    if missing:
        cache.update(decode(src["path"], missing, P["fps"]))
    raw = np.stack([pinned[k] if k in pinned else cache[k] for k in ix])
    source_hash = pixels(raw)
    if "freeze_after" in view:
        last = ix.index(src["anchors"]["first_wall_collision"] + view["freeze_after"])
        raw[last + 1 :] = raw[last]
    edit_slots(raw, src, ix, view)
    return transform(raw, view, interpolation, view_crop(src, view)), dict(
        indices=ix, source_sha=source_hash, path=spec["video"]
    )


def camera_axes(camera):
    """World y is up. Zero yaw looks along +z. Depth increases away from the eye."""
    yaw, pitch = np.deg2rad([camera["yaw_deg"], camera["elevation_deg"]])
    right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
    forward = np.array([np.sin(yaw) * np.cos(pitch), -np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
    return np.stack([right, np.cross(forward, right), forward])


def mesh_pose(static, objects, index):
    # Physion records the local mesh, instance scale, xyzw rotation and origin separately.
    from scipy.spatial.transform import Rotation

    local = static["mesh"][f"vertices_{index}"].astype(float) * static["scale"][index]
    faces = static["mesh"][f"faces_{index}"].astype(int)
    need(
        faces.ndim == 2 and faces.shape[1] == 3 and faces.min() >= 0 and faces.max() < len(local), "bad mesh"
    )
    pose = Rotation.from_quat(objects["rotations"][index])
    world = pose.apply(local) + objects["positions"][index]
    need(np.isfinite(world).all(), "nonfinite pose")
    return world, faces


def raster_object(rgb, depth, owner, vertices, faces, base, light, ambient, identity):
    """Two-sided Lambert-shaded orthographic triangles with a per-pixel z buffer."""
    height, width = depth.shape
    for tri in vertices[faces]:
        a, b, c = tri
        x0, y0 = np.maximum(np.ceil(tri[:, :2].min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.floor(tri[:, :2].max(0)).astype(int), [width - 1, height - 1])
        if x1 < x0 or y1 < y0:
            continue
        u, v = b - a, c - a
        normal = np.cross(u, v)
        det = normal[2]
        if abs(det) < 1e-10:
            continue
        sy, sx = slice(y0, y1 + 1), slice(x0, x1 + 1)
        yy, xx = np.ogrid[sy, sx]
        dx, dy = xx - a[0], yy - a[1]
        s = (dx * v[1] - dy * v[0]) / det
        t = (dy * u[0] - dx * u[1]) / det
        z = a[2] + s * u[2] + t * v[2]
        visible = (s >= -1e-8) & (t >= -1e-8) & (s + t <= 1 + 1e-8) & (z < depth[sy, sx])
        if not visible.any():
            continue
        normal *= -np.sign(det) / np.linalg.norm(normal)
        intensity = ambient + (1 - ambient) * max(0.0, float(normal @ light))
        rgb[sy, sx][visible] = np.rint(np.array(base) * intensity).clip(0, 255)
        depth[sy, sx][visible] = z[visible]
        owner[sy, sx][visible] = identity


def render_mesh(src, k, scene):
    """Reproject recorded geometry, never the original RGB image or a future state."""
    camera = scene["camera"]
    axes = camera_axes(camera)
    width, height = scene["resolution"]
    rgb = np.full((height, width, 3), scene["background"], np.uint8)
    owner = np.zeros((height, width), np.uint8)
    depth = np.full((height, width), np.inf)
    center = np.array([(width - 1) / 2, (height - 1) / 2, 0.0])
    light = np.array(scene["light"], float)
    light /= np.linalg.norm(light)
    objects = src["frames"][f"{k:04d}"]["objects"]
    metadata = {}
    for identity, role in enumerate(("wall", "target"), 1):
        i = src[role]
        world, faces = mesh_pose(src["static"], objects, i)
        projected = (world - camera["center"]) @ axes.T * camera["pixels_per_meter"]
        projected[:, 1] *= -1
        projected += center
        lo, hi = projected[:, :2].min(0), projected[:, :2].max(0)
        if role == "target":
            need((lo >= 0).all() and (hi < [width, height]).all(), "camera clips target")
        metadata[role] = dict(
            mesh=src["static"]["model_names"][i].decode(),
            vertices_sha256=pixels(world),
            faces_sha256=pixels(faces),
            bounds_px=[*lo.tolist(), *hi.tolist()],
        )
        raster_object(
            rgb, depth, owner, projected, faces, scene[role + "_color"], light, scene["ambient"], identity
        )
    y, x = np.where(owner == 2)
    wy, wx = np.where(owner == 1)
    need(len(x) > 0 and len(wx) > 0, "missing rendered geometry")
    return rgb, dict(
        metadata,
        centroid_px=[float(x.mean()), float(y.mean())],
        wall_x=float(wx.mean()),
        target_pixels=len(x),
        wall_pixels=len(wx),
        mask_sha256=pixels(owner),
        rgb_sha256=pixels(rgb),
        horizontal_gap_px=int(max(wx.min() - x.max(), x.min() - wx.max()) - 1),
    )


def planar_image(scene, ox, wx, y):
    """Rasterize an opaque disk and rectangular wall. Pixel centers are integers."""
    w, h = scene["resolution"]
    r = scene["radius"]
    a, b = scene["wall_half_width"], scene["wall_half_height"]
    pad = scene["min_border"]
    need(
        min(
            ox - r,
            w - 1 - ox - r,
            y - r,
            h - 1 - y - r,
            wx - a,
            w - 1 - wx - a,
            h // 2 - b,
            h - 1 - h // 2 - b,
        )
        >= pad
        and abs(y - h // 2) + r <= b,
        "geometry outside safe area",
    )
    gap = abs(wx - ox) - r - a
    need(gap >= scene["min_gap"], "insufficient clearance")
    rgb = np.full((h, w, 3), scene["background"], np.uint8)
    owner = np.zeros((h, w), np.uint8)
    depth = np.full((h, w), np.inf)
    # Reuse the triangle depth renderer for the flat wall. Integer disk has exact symmetry.
    vertices = np.array([[wx + i * a, h // 2 + j * b, 0.0] for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]])
    raster_object(
        rgb,
        depth,
        owner,
        vertices,
        np.array([[0, 1, 2], [0, 2, 3]]),
        scene["wall_color"],
        np.array([0.0, 0.0, -1.0]),
        1.0,
        1,
    )
    cv2.circle(rgb, (ox, y), r, scene["target_color"], -1)
    target = np.all(rgb == scene["target_color"], axis=-1)
    wall = np.all(rgb == scene["wall_color"], axis=-1)
    yy, xx = np.where(target)
    wy, ww = np.where(wall)
    need(
        len(xx) > 0
        and len(ww) == (2 * a + 1) * (2 * b + 1)
        and float(xx.mean()) == ox
        and float(yy.mean()) == y
        and float(ww.mean()) == wx,
        "pixel centers or size mismatch",
    )
    measured = int(max(ww.min() - xx.max(), xx.min() - ww.max()))
    need(measured == gap and int(xx.max() - xx.min()) == 2 * r, "pixel and formula gap mismatch")
    return rgb, dict(
        object_x=ox,
        wall_x=wx,
        object_y=y,
        center_distance=abs(wx - ox),
        gap=gap,
        pixel_gap=measured,
        blank_columns=measured - 1,
        target_pixels=len(xx),
        wall_pixels=len(ww),
        object_mask=pixels(target),
        wall_mask=pixels(wall),
        sha=pixels(rgb),
    )


def layout_pairs(scene, layout, images):
    """Check absolute-position strategy, reference side, and interventions before scoring."""
    result = {}
    for side in scene["sides"]:
        sign = 1 if side == "right" else -1

        def project(x):
            return x if sign == 1 else scene["resolution"][0] - 1 - x

        pairs = {}
        for name, coords in layout["conditions"].items():
            clips = []
            for x, w in zip(coords["object_x"], coords["wall_x"], strict=True):
                need(w > x, "canonical layout must have wall on right")
                rgb, m = planar_image(scene, project(x), project(w), layout["object_y"])
                images.setdefault(m["sha"], rgb)
                clips.append(m)
            u, v = clips
            diff = v["gap"] - u["gap"]
            need(abs(diff) >= scene["min_difference"], "gap difference below threshold")
            dx = v["object_x"] - u["object_x"]
            dw = v["wall_x"] - u["wall_x"]
            # A fixed wall on this side would imply -sign * dx.
            shortcut = -sign * dx
            role = scene["roles"][name]
            valid = {
                "fixed_wall": dw == 0 and shortcut == diff,
                "fixed_object": dx == 0 and dw != 0,
                "congruent": dw != 0 and shortcut * diff > 0,
                "conflict": dw != 0 and shortcut * diff < 0,
            }
            need(valid[role] and sign * dw + shortcut == diff, "incorrect relative-distance role")
            pairs[name] = dict(
                clips=clips, delta=diff, object_delta=dx, wall_delta=dw, object_rule=shortcut, role=role
            )
        for left, right in scene["counterfactuals"]:
            u, v = pairs[left], pairs[right]
            need(
                u["delta"] * v["delta"] < 0 and u["object_delta"] == v["object_delta"],
                "no counterfactual reversal",
            )
            for a, b in zip(u["clips"], v["clips"]):
                need(a["object_mask"] == b["object_mask"], "counterfactual changed object pixels")
                first, second = images[a["sha"]], images[b["sha"]]
                wall = np.all(first == scene["wall_color"], axis=-1) | np.all(
                    second == scene["wall_color"], axis=-1
                )
                need(np.array_equal(first[~wall], second[~wall]), "non-wall pixel intervention")
            if u["role"] == "congruent" and v["role"] == "conflict":
                need(
                    u["wall_delta"] * v["wall_delta"] > 0 and u["delta"] == -v["delta"],
                    "wall rank or effect magnitude changed",
                )
        result[side] = pairs
    return result
