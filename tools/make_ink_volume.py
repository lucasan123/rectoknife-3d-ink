#!/usr/bin/env python3
"""Write a 3D ink volume (OME-Zarr v2, uint8 = probability x 255) in the voxel frame of the source CT.

Same model input, normalisation, LN-STAD and Gaussian blending as `src/predict_volume_3d.py`, with:
- one global crop grid (multiples of crop/2), so the result does not depend on how the job is split;
- the output array has the full CT shape: any tifxyz or VC3D overlay made on that CT lines up with no offset
  (chunks outside the computed region are not stored and read as 0);
- resumable z-slabs, and `--shard i/n` to split the region along x (whole output chunks) over several GPUs.

Every forward pass still sees one raw CT crop (160^3 = 1.5 mm at 9.4 um) and nothing else.
All checkpoints must share the same crop size (true for the three All-Star models).

  python tools/make_ink_volume.py --volume <CT .zarr url or path> --out PHerc0841_ink3d.zarr \
      --checkpoints a.pt b.pt c.pt --weights 0.4 0.3 0.3 --roi z0 y0 x0 z1 y1 x1 --shard 0/2 --device cuda:0
  python tools/make_ink_volume.py --out PHerc0841_ink3d.zarr --finish      # pyramid + metadata, after all shards
"""
import argparse
import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numcodecs
import numpy as np
import zarr
from numcodecs import Blosc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reserved_regions import ELIGIBLE_SCROLLS, normalize_scroll_name  # noqa: E402

COMP = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)


def check_space(path, min_gb):
    """Stop before a disk fills up. Under WSL the Linux disk looks almost empty while the Windows drive behind it is full, so check both."""
    for d in {str(Path(path).resolve().parent), "/mnt/c" if os.path.isdir("/mnt/c/Windows") else None} - {None}:
        free = shutil.disk_usage(d).free / 2 ** 30
        if free < min_gb:
            sys.exit(f"only {free:.0f} GB free on {d} (limit --min-free-gb {min_gb:g}): stopped, run the same command again to resume")


class CT:
    """Random access to level 0 of a uint8 zarr v2 volume (http(s) or local). Chunks are kept in RAM only (LRU), unless `cache` is given."""

    def __init__(self, url, cache=None, max_chunks=700):
        self.mem, self.max, self.lock, self.pool = OrderedDict(), max_chunks, threading.Lock(), ThreadPoolExecutor(24)
        self.url = url.rstrip("/") + ("" if url.rstrip("/").endswith("/0") else "/0")
        self.http = self.url.startswith("http")
        z = json.loads(self._get(".zarray"))
        assert z["zarr_format"] == 2 and z["dtype"] == "|u1" and z["order"] == "C" and not z.get("filters"), z
        self.shape, self.c = tuple(z["shape"]), tuple(z["chunks"])
        self.codec = numcodecs.get_codec(z["compressor"]) if z["compressor"] else None
        self.sep, self.fill = z.get("dimension_separator", "."), z["fill_value"] or 0
        self.cache = Path(cache) if cache else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)

    def _get(self, key):
        if not self.http:
            p = Path(self.url) / key
            return p.read_bytes() if p.exists() else None
        for t in range(6):
            try:
                return urllib.request.urlopen(f"{self.url}/{key}", timeout=30).read()
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return None
                if t == 5:
                    raise
            except Exception:
                if t == 5:
                    raise
            time.sleep(1.5 * (t + 1))

    def chunk(self, k):
        f = self.cache / ("c_%d_%d_%d.bin" % k) if self.cache else None
        if f is not None and f.exists():
            b = f.read_bytes()
        else:
            b = self._get(self.sep.join(map(str, k))) or b""
            if f is not None:
                t = f.with_suffix(f".{os.getpid()}.tmp"); t.write_bytes(b); t.replace(f)
        if not b:
            return np.full(self.c, self.fill, np.uint8)
        return np.frombuffer(self.codec.decode(b) if self.codec else b, np.uint8).reshape(self.c)

    def get(self, k):
        with self.lock:
            f = self.mem.pop(k, None)
            if f is None or (f.done() and f.exception()):
                f = self.pool.submit(self.chunk, k)
            self.mem[k] = f
            while len(self.mem) > self.max:
                self.mem.popitem(last=False)
        return f

    def slab(self, z0, z1, y0, y1, x0, x1):
        """Dense [z0:z1, y0:y1, x0:x1]; voxels outside the volume are 0."""
        out = np.zeros((z1 - z0, y1 - y0, x1 - x0), np.uint8); a, b = (z0, y0, x0), (z1, y1, x1)
        rng = [range(max(0, a[i]) // self.c[i], (min(b[i], self.shape[i]) - 1) // self.c[i] + 1) for i in range(3)]

        for k, f in [(k, self.get(k)) for k in ((i, j, k) for i in rng[0] for j in rng[1] for k in rng[2])]:
            ch = f.result(); s, d = [], []
            for i in range(3):
                o = k[i] * self.c[i]; lo, hi = max(a[i], o), min(b[i], o + self.c[i], self.shape[i])
                s.append(slice(lo - o, hi - o)); d.append(slice(lo - a[i], hi - a[i]))
            out[tuple(d)] = ch[tuple(s)]
        return out


def guard_reserved(url, shape, z1_read, allow):
    """Refuse to read the reserved top third of the 13 Grand Prize scrolls."""
    m = re.search(r"PHerc[A-Za-z0-9]+", url); sc = normalize_scroll_name(m.group(0)) if m else None
    spec = ELIGIBLE_SCROLLS.get(sc)
    if spec is None:
        return
    lim = int(np.floor(2 * shape[0] / 3))
    if z1_read > lim and not allow:
        sys.exit(f"{sc}: this job reads CT up to z={z1_read}, inside the reserved region [{lim}, {shape[0]}). "
                 "Lower --roi z1, or pass --allow-reserved for private development use only.")


def run(a):
    import torch
    from infer_3d import ln_stad_crop_gpu, make_gaussian_weight_3d, normalize_ct_crop
    from predict_volume_3d import load_trained_model
    dev = a.device; torch.set_num_threads(4)
    ct = CT(a.volume, a.cache); Z, Y, X = ct.shape
    models = []
    for p in a.checkpoints:
        m, ck = load_trained_model(p, dev, dinovol_repo=a.dinovol_repo); models.append((m.eval(), int(ck.get("crop_size", 128)), str(ck.get("ct_norm", "robust"))))
    cs = models[0][1]; assert all(m[1] == cs for m in models), "all checkpoints must share the crop size"
    st = cs // 2; w = np.array(a.weights or [1.0] * len(models), float); w /= w.sum()
    r = a.roi; r = [max(0, v) for v in r[:3]] + [min(v, s) for v, s in zip(r[3:], ct.shape)]
    H = 128  # output slab height = zarr chunk height
    slabs = list(range(r[0] // H, (r[3] - 1) // H + 1)); full = list(map(int, r))
    si, sn = map(int, a.shard.split("/")); part = np.array_split(np.arange(r[2] // H, (r[5] - 1) // H + 1), sn)[si]
    r[2], r[5] = max(r[2], int(part[0]) * H), min(r[5], (int(part[-1]) + 1) * H)
    guard_reserved(a.volume, ct.shape, (r[3] - 1) // st * st + cs, a.allow_reserved)
    root = zarr.open_group(zarr.DirectoryStore(a.out), mode="a")
    out = root.require_dataset("0", shape=ct.shape, chunks=(H,) * 3, dtype="u1", compressor=COMP, fill_value=0, exact=True, write_empty_chunks=False)
    if si == 0:
        root.attrs["rectoknife"] = {"source_volume": a.volume, "roi_zyx": full, "checkpoints": [Path(p).name for p in a.checkpoints], "weights": w.round(4).tolist(),
                                    "crop_size": cs, "stride": st, "ln_stad_steps": 0 if a.no_ln_stad else 4, "value": "round(255 * ink probability); 0 also outside roi_zyx"}
    mark = Path(a.out) / ".done" / f"x{r[2]}_{r[5]}"; mark.mkdir(parents=True, exist_ok=True)
    todo = [s for s in slabs if not (mark / str(s)).exists()]
    if not todo:
        print("nothing to do"); return
    g = torch.from_numpy(make_gaussian_weight_3d((cs,) * 3)).to(dev)
    # on a complete grid the blending denominator is periodic with period = stride
    per = sum(g[i * st:(i + 1) * st, j * st:(j + 1) * st, k * st:(k + 1) * st] for i in range(2) for j in range(2) for k in range(2))
    gn = g / per.repeat(2, 2, 2)
    # at the low faces of the CT (index < stride) fewer crops overlap: refuse instead of writing darker voxels
    assert min(r[:3]) >= st, f"ROI must start at index >= {st} on every axis"
    ys = range((r[1] - cs) // st * st + st, r[4], st); xs = range((r[2] - cs) // st * st + st, r[5], st)
    y0, y1, x0, x1 = ys[0], ys[-1] + cs, xs[0], xs[-1] + cs
    ct.max = (-(-cs // ct.c[0]) + 1) * ((y1 - y0) // ct.c[1] + 2) * ((x1 - x0) // ct.c[2] + 2)   # the z rows touched by one crop
    lut = np.clip(np.rint(np.arange(65536) / 65000 * 255), 0, 255).astype(np.uint8)
    exn = ThreadPoolExecutor(6); n = skipped = 0; t0 = time.time()

    def prep(vol, zz, yy, xx):
        c = vol[zz:zz + cs, yy:yy + cs, xx:xx + cs]
        if np.count_nonzero(c) < 512:
            return None
        by = {s: normalize_ct_crop(c, scheme=s) for s in {m[2] for m in models}}
        return yy, xx, by
    for run_start in [s for s in todo if s - 1 not in todo]:             # contiguous groups of slabs
        run_end = run_start
        while run_end + 1 in todo:
            run_end += 1
        lo, hi = max(run_start * H, r[0]), min((run_end + 1) * H, r[3])
        zs = range((lo - cs) // st * st + st, hi, st); base = zs[0]
        acc = np.zeros((cs + H, y1 - y0, x1 - x0), np.uint16); nxt = run_start  # fixed point, 1.0 = 65000
        with ThreadPoolExecutor(1) as exs, torch.no_grad():
            load = lambda z: ct.slab(z, z + cs, y0, y1, x0, x1)
            fut = exs.submit(load, zs[0])
            for zi, z in enumerate(zs):
                check_space(a.out, a.min_free_gb); vol = fut.result()
                if zi + 1 < len(zs):
                    fut = exs.submit(load, zs[zi + 1])
                jobs = iter([(yy - y0, xx - x0) for yy in ys for xx in xs]); dq = deque(exn.submit(prep, vol, 0, *j) for _, j in zip(range(16), jobs))
                while dq:
                    q = dq.popleft().result(); j = next(jobs, None)
                    if j is not None:
                        dq.append(exn.submit(prep, vol, 0, *j))
                    if q is None:
                        skipped += 1; continue
                    yy, xx, by = q; t = {s: torch.from_numpy(v)[None, None].to(dev) for s, v in by.items()}; p = 0
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        for (m, _, nm), mw in zip(models, w):
                            o = m(t[nm]); pi = torch.sigmoid(o["ink"].float())[0, 0]
                            p = p + float(mw) * (pi if a.no_ln_stad else ln_stad_crop_gpu(pi, o["normal"].float()[0], steps=4))
                    acc[z - base:z - base + cs, yy:yy + cs, xx:xx + cs] += (p.float() * gn * 65000).round_().to(torch.int32).to(torch.uint16).cpu().numpy(); n += 1
                safe = z + st if zi + 1 < len(zs) else hi                 # planes below `safe` are final
                while nxt <= run_end and min((nxt + 1) * H, hi) <= safe:
                    a0, a1 = max(nxt * H, lo), min((nxt + 1) * H, hi)
                    u = lut[acc[a0 - base:a1 - base, r[1] - y0:r[4] - y0, r[2] - x0:r[5] - x0]]
                    out[a0:a1, r[1]:r[4], r[2]:r[5]] = u; (mark / str(nxt)).touch(); nxt += 1
                    print(f"slab z=[{a0},{a1}) written | crops {n} empty {skipped} | {(time.time() - t0) / max(n, 1):.3f} s/crop | {time.time() - t0:.0f} s", flush=True)
                nb = min(max(lo, nxt * H), z + st) if nxt <= run_end else z + st
                if nb > base:                                             # slide the accumulator
                    k = nb - base
                    for q in range(0, len(acc) - k, k):
                        acc[q:q + k][:len(acc) - k - q] = acc[q + k:q + 2 * k]
                    acc[-k:] = 0; base = nb


def finish(a):
    """Mean-pooled pyramid (levels 1-5) of the computed region + OME-Zarr 0.4 multiscales metadata."""
    root = zarr.open_group(zarr.DirectoryStore(a.out), mode="a"); info = root.attrs["rectoknife"]; r = info["roi_zyx"]
    m = re.search(r"-([0-9.]+)um-", info["source_volume"]); um = float(m.group(1)) if m else 1.0
    for l in range(1, 6):
        s = root[str(l - 1)]; shp = tuple(-(-v // 2) for v in s.shape)
        d = root.require_dataset(str(l), shape=shp, chunks=(128,) * 3, dtype="u1", compressor=COMP, fill_value=0, exact=True, write_empty_chunks=False)
        lo = [(v >> l) // 128 for v in r[:3]]; hi = [((v - 1) >> l) // 128 + 1 for v in r[3:]]

        def one(k):
            o = [128 * v for v in k]; e = [min(q + 128, v) for q, v in zip(o, shp)]
            b = s[tuple(slice(2 * p, 2 * q) for p, q in zip(o, e))].astype(np.float32)
            b = np.pad(b, [(0, 2 * (q - p) - n) for p, q, n in zip(o, e, b.shape)], mode="edge")
            d[tuple(slice(p, q) for p, q in zip(o, e))] = np.rint(b.reshape(b.shape[0] // 2, 2, b.shape[1] // 2, 2, b.shape[2] // 2, 2).mean((1, 3, 5))).astype(np.uint8)
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, [(i, j, k) for i in range(lo[0], hi[0]) for j in range(lo[1], hi[1]) for k in range(lo[2], hi[2])]))
    root.attrs["multiscales"] = [{"version": "0.4", "name": Path(a.out).name, "type": "mean", "axes": [{"name": n, "type": "space", "unit": "micrometer"} for n in "zyx"],
                                  "datasets": [{"path": str(l), "coordinateTransformations": [{"type": "scale", "scale": [um * 2 ** l] * 3}]} for l in range(6)]}]
    (Path(a.out) / "meta.json").write_text(json.dumps({"uuid": Path(a.out).name, "name": Path(a.out).name, "type": "vol", "format": "zarr", "voxelsize": um,
                                                       "height": root["0"].shape[1], "width": root["0"].shape[2], "slices": root["0"].shape[0], "min": 0.0, "max": 255.0}, indent=1))
    print("pyramid and metadata written")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--volume"); p.add_argument("--out", required=True); p.add_argument("--checkpoints", nargs="+"); p.add_argument("--weights", nargs="+", type=float)
    p.add_argument("--roi", nargs=6, type=int, metavar=("z0", "y0", "x0", "z1", "y1", "x1")); p.add_argument("--shard", default="0/1"); p.add_argument("--device", default="cuda:0")
    p.add_argument("--dinovol-repo", default=None); p.add_argument("--cache", default=None, help="optional folder that keeps the downloaded CT chunks (default: RAM only, nothing kept on disk)"); p.add_argument("--min-free-gb", type=float, default=20); p.add_argument("--no-ln-stad", action="store_true")
    p.add_argument("--allow-reserved", action="store_true"); p.add_argument("--finish", action="store_true")
    a = p.parse_args(); finish(a) if a.finish else run(a)
