"""Read-only loaders for the retained pairs in data/cases.csv.gz."""

import io
import tarfile
import zipfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

cv2.setNumThreads(0)

R = 1200.0


@lru_cache(maxsize=1)
def tum_archive(path):
    buf = {}
    with tarfile.open(path, "r|gz", bufsize=1024 * 1024) as tar:
        for m in tar:
            if not m.isfile():
                continue
            if m.name.endswith("/groundtruth.txt"):
                pose = np.loadtxt(io.BytesIO(tar.extractfile(m).read()))
            elif "/depth/" in m.name and m.name.endswith(".png"):
                buf[float(Path(m.name).stem)] = tar.extractfile(m).read()
    pose = pose[np.isfinite(pose).all(1) & (np.linalg.norm(pose[:, 4:], axis=1) > 0)]
    return buf, pose[np.unique(pose[:, 0], return_index=True)[1]]


def load_pair(root, r):
    """Return input and withheld observations separately. Coordinates are in mm."""
    ds = r.dataset
    i = int(r.case.split("_")[1])
    if ds == "mesh":
        return replica(
            root / "Replica-Dateset" / r.scene / "mesh.ply", i, r.slot, r.triangle, r.density
        )
    gap = int(r.gap)
    if ds == "sixth":
        with zipfile.ZipFile(root / "3RScan" / r.unit / "sequence.zip") as z:
            cal = info(z)
            x, raw, j = inputs(z, cal, 10000 + i, r.slot, gap)
            return x, (raw, cloud(z, j, cal)[0])
    mid = int(r.frame)
    idx = np.array([mid - gap, mid + gap, mid])
    if ds == "tum":
        buf, pose = tum_archive(root / "TUM_RGBD/archives/raw" / r.archive)
        times = np.array(sorted(buf))[idx]
        a, b, q = [tum_cloud(buf[t], t, pose)[0] for t in times]
        seed = [19301, i, gap, r.slot]
    elif ds in ("ark", "fresh", "holdout"):
        base = root / "ARKitScenes/raw" / ("Validation" if ds == "ark" else "Training") / r.video
        t = np.loadtxt(base / "lowres_wide.traj")
        with (
            zipfile.ZipFile(base / "lowres_depth.zip") as z,
            zipfile.ZipFile(base / "lowres_wide_intrinsics.zip") as cal,
        ):
            files = [f for f in z.namelist() if f.endswith(".png")]
            stamps = np.array([float(Path(f).stem.split("_")[-1]) for f in files])
            ids = np.abs(stamps[:, None] - t[idx, 0]).argmin(0)
            assert len(set(ids)) == 3 and np.max(abs(stamps[ids] - t[idx, 0])) <= 0.0010001
            a, b, q = [decode(z, cal, r.video, files[j], t[k])[0] for j, k in zip(ids, idx)]
        seed = [161119, int(r.video), r.slot, gap]
    elif ds in ("seven", "rgbd"):
        name = "7Scenes" if ds == "seven" else "RGBDScenesV2"
        prefix = f"{name}/data/{r.unit}/"
        folder = prefix + (r.video[len(r.unit) + 1 :] + "/" if ds == "seven" else "")
        with zipfile.ZipFile(root / name / "archives/unicorrn" / (name + ".zip")) as z:
            mat = np.loadtxt(io.BytesIO(z.read(prefix + "camera-intrinsics.txt")))
            frames = sorted(n for n in z.namelist() if n.startswith(folder + "depth_"))
            a, b, q = [scene_cloud(z, frames[j], mat) for j in idx]
        seed = [23071 if ds == "seven" else 24071, i, r.slot, gap]
    else:
        raise ValueError(ds)
    rng = np.random.default_rng(seed)
    a, b = [p[rng.permutation(len(p))] for p in (a, b)]
    if ds in ("seven", "rgbd"):
        a, b = a[:40960], b[:40960]
        q = q[rng.permutation(len(q))[:32768]]
    return np.vstack([a[:8192], b[:8192]]), ([a[8192:], b[8192:]], q)


def replica(path, i, slot, triangle, density):
    pts, tri, area, mid, r = geometry(path)
    idx = np.random.default_rng([18066, i]).choice(len(tri), 3, p=area / area.sum())[slot]
    assert idx == int(triangle)
    rng = np.random.default_rng([18067, i, slot])
    a, b, c = pts[tri[idx]]
    anchor = sample(rng, pts[tri[[idx]]], np.ones(1), 1)[0]
    normal = np.cross(b - a, c - a)
    axis = np.cross(normal, rng.normal(size=3))
    axis /= np.linalg.norm(axis)
    inside = (np.linalg.norm(mid - anchor, axis=1) <= 3500.0 + r) & (area > 0)
    t = pts[tri[inside]]
    prob = area[inside] / area[inside].sum()
    centers = [anchor + sign * 300.0 * axis for sign in (-1, 1)]
    probes = [within(rng, t, prob, c, axis, 32768, False) for c in centers]
    for kind in ["uniform", "gradient"]:
        x = np.vstack([within(rng, t, prob, c, axis, 8192, kind == "gradient") for c in centers])
        if kind == density:
            return x, ((t - anchor).astype("f"), anchor, probes)
    raise ValueError(density)


def tum_cloud(data, t, pose):
    j = np.searchsorted(pose[:, 0], t)
    if not 0 < j < len(pose):
        raise ValueError("outside pose interval")
    times = pose[j - 1 : j + 1, 0]
    dt = np.max(np.abs(times - t))
    if dt > 0.0200001:
        raise ValueError("pose gap")
    w = (t - times[0]) / (times[1] - times[0])
    tr = 1000 * ((1 - w) * pose[j - 1, 1:4] + w * pose[j, 1:4])
    rot = Slerp(times, Rotation.from_quat(pose[j - 1 : j + 1, 4:]))(t).as_matrix()
    depth = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    assert depth.dtype == np.uint16 and depth.shape == (480, 640)
    v, u = np.nonzero(depth)
    z = depth[v, u].astype(float) * 0.2
    p = np.c_[(u - 319.5) * z / 525.0, (v - 239.5) * z / 525.0, z]
    world = p @ rot.T + tr
    np.testing.assert_allclose((world[::251] - tr) @ rot, p[::251], rtol=0, atol=1e-8)
    return world, dt, tr


def info(f):
    a = dict(v.split(" = ", 1) for v in f.read("_info.txt").decode().splitlines() if " = " in v)
    h = np.fromstring(a["m_calibrationDepthIntrinsic"], sep=" ").reshape(4, 4)[:3, :3]
    return (
        int(a["m_frames.size"]),
        int(a["m_depthHeight"]),
        int(a["m_depthWidth"]),
        float(a["m_depthShift"]),
        h,
    )


def cloud(f, j, cal):
    n, h, w, shift, mat = cal
    assert 0 <= j < n
    p = f"frame-{j:06d}."
    pose = np.loadtxt(io.BytesIO(f.read(p + "pose.txt")))
    img = cv2.imdecode(np.frombuffer(f.read(p + "depth.pgm"), np.uint8), cv2.IMREAD_UNCHANGED)
    assert img.dtype == np.uint16 and img.shape == (h, w) and shift == 1000.0
    assert pose.shape == (4, 4) and np.isfinite(pose).all()
    np.testing.assert_allclose(pose[3], [0, 0, 0, 1], atol=1e-5)
    A = pose[:3, :3]
    np.testing.assert_allclose(A.T @ A, np.eye(3), rtol=0, atol=1e-3)
    v, u = np.nonzero(img)
    coord = np.stack([u, v, np.ones(len(v))], 1) @ np.linalg.inv(mat).T
    d = img[v, u].astype(float)
    x = (coord * d[:, None]) @ A.T + 1000 * pose[:3, 3]
    return x, pose


def inputs(f, cal, i, a, gap):
    j = round((cal[0] - 1) * a / 4)
    rng = np.random.default_rng(1295000 + 3 * i + a)
    raw = [cloud(f, k, cal)[0] for k in (j - gap, j + gap)]
    n = min(8192, *map(len, raw))
    indices = [rng.permutation(len(x)) for x in raw]
    x = np.vstack([r[t[:n]] for r, t in zip(raw, indices)])
    probes = [r[t[n:]] for r, t in zip(raw, indices)]
    return x, probes, j


def decode(z, cal, v, path, row):
    img = cv2.imdecode(np.frombuffer(z.read(path), np.uint8), cv2.IMREAD_UNCHANGED)
    token = Path(path).stem
    assert token.startswith(v + "_") and img.dtype == np.uint16
    pin = cal.read("lowres_wide_intrinsics/" + token + ".pincam").decode()
    w, h, fx, fy, cx, cy = np.fromstring(pin, sep=" ")
    assert img.shape == (h, w) and fx > 0 and fy > 0
    j, i = np.nonzero(img)
    depth = img[j, i].astype(float)
    camera = np.column_stack([(i - cx) / fx, (j - cy) / fy, np.ones(len(i))]) * depth[:, None]
    rot = cv2.Rodrigues(row[1:4])[0]
    tr = row[4:7] * 1000.0
    world = (camera - tr) @ rot
    assert np.isfinite(world).all() and abs(np.linalg.det(rot) - 1) < 1e-9
    # Independent inverse via a homogeneous transform.
    m = np.eye(4)
    m[:3, :3] = rot
    m[:3, 3] = tr
    inds = np.arange(0, len(camera), 499)
    back = np.linalg.inv(m) @ np.vstack([camera[inds].T, np.ones(len(inds))])
    np.testing.assert_allclose(back[:3].T, world[inds], rtol=0, atol=1e-7)
    return world, img, -rot.T @ tr


def scene_cloud(z, fn, K):
    depth = cv2.imdecode(np.frombuffer(z.read(fn), np.uint8), -1)
    assert depth.dtype == np.uint16 and depth.ndim == 2
    pose = np.loadtxt(io.BytesIO(z.read(fn.replace("/depth_", "/pose_").replace(".png", ".txt"))))
    if not np.isfinite(pose).all() or not np.allclose(
        pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=0.001
    ):
        raise ValueError("pose")
    v, u = np.where((depth > 0) & (depth < 65535))
    q = np.c_[(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(v))] * depth[v, u, None]
    return q @ pose[:3, :3].T + pose[:3, 3] * 1000


def sample(rng, t, p, n):
    u, v = rng.uniform(size=(2, n, 1))
    a, b, c = t[rng.choice(len(t), n, p=p)].transpose(1, 0, 2)
    return a + np.sqrt(u) * ((1 - v) * (b - a) + v * (c - a))


def within(rng, t, p, c, axis, n, bias):
    out = []
    for _ in range(200):
        y = sample(rng, t, p, n)
        y = y[np.linalg.norm(y - c, axis=1) < R]
        if bias:
            accept = 4.0 ** (((y - c) @ axis) / R - 1)
            y = y[rng.random(len(y)) < accept]
        out.append(y)
        if sum(map(len, out)) >= n:
            return np.vstack(out)[:n]
    raise RuntimeError("Unable to draw a full local surface sample")


def geometry(f):
    from plyfile import PlyData

    mesh = PlyData.read(f, known_list_len={"face": {"vertex_indices": 4}})
    pts = np.column_stack([mesh["vertex"][k] for k in "xyz"]).astype("d") * 1000.0
    quads = mesh["face"]["vertex_indices"]
    assert 2000 < np.ptp(pts, axis=0).max() < 200000 and np.isfinite(pts).all()
    tri = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    assert tri.min() >= 0 and tri.max() < len(pts)
    area = []
    mid = []
    r = []
    for j in range(0, len(tri), 100000):
        x = pts[tri[j : j + 100000]]
        y = x.mean(1)
        a, b, c = x.transpose(1, 0, 2)
        area.append(np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5)
        mid.append(y)
        r.append(np.linalg.norm(x - y[:, None, :], axis=2).max(axis=1))
    return pts, tri, np.concatenate(area), np.vstack(mid), np.concatenate(r)
