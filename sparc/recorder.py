"""Writes a run to disk as compact binary frames the three.js viewer can load directly.

Layout of runs/<name>/:
  manifest.json   counts, bounds, layers, node ids and layer of each node
  edges.bin       uint32 (E, 2)  from, to - every connection that existed at any point in the run, in
                  the order they first appeared
  edge_life.bin   int32 (E, 2)  first frame each connection exists, and the frame it was pruned (-1 if
                  it lasted to the end). manifest "edge_counts": how many exist at each frame
  positions.bin   float32 (F, N, 3)
  weights.bin     float32 snapshots, one per change; manifest "weight_frames" says at which frame each
                  starts and "weight_counts" how many weights it holds. Snapshot k holds one weight per
                  connection seen so far, in edges.bin order (0 for connections already pruned)
  biases.bin      float32 (B, N)  same, with "bias_frames"
  resultants.bin  float32 (F, N, 3)  each node's resultant vector (only when the motion provides one)
  image.bin       uint8 (rows, cols)  the input image shown on the left wall (manifest "input_image"), or
  images.bin      uint8 (F, rows, cols)  one per frame when the image changes (training on the whole
                  data set): manifest "input_image" then has "per_frame", "labels" and "indices"
  <extra>.bin     per-frame extras, e.g. spikes.bin / charge.bin uint8 (F, ticks, N) for spiking runs
                  (manifest "extras" gives each one's dtype and per-frame shape)
  collisions.bin  float32 (K, 8)  every impact: absolute time (frame + fraction), time within the frame,
                  node i, node j, contact x, y, z, 1 if it created a connection (manifest "collisions")
All little-endian, frames appended in order, so long runs stream to disk. Weights and biases are
only written when they change, so a static network costs one snapshot instead of one per frame.
"""

import json
from pathlib import Path

import numpy as np

from .network import Network


class RunRecorder:
    def __init__(self, run_dir: str | Path, net: Network):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.net = net
        self.frames = 0
        self.edge_counts = []  # connections that exist at each frame
        self._row = {}  # connection id -> its row in edges.bin
        self._edges = []  # (from, to) per row
        self._life = []  # [first frame, pruned frame or -1] per row
        self._rows_now = np.empty(0, dtype=np.int64)
        self.weight_counts = []
        self.collision_count = 0
        self._files = {
            name: open(self.dir / f"{name}.bin", "wb") for name in ("positions", "weights", "biases")
        }
        self._last = {"weights": None, "biases": None}
        self.snapshot_frames = {"weights": [], "biases": []}
        self.has_resultants = False
        self.extras = {}
        self.meta = {}  # extra facts about the run (e.g. physics settings), saved into the manifest

    def _snapshot(self, name: str, values) -> None:
        arr = values.detach().cpu().numpy().astype("<f4")
        if name == "weights":  # one slot per connection ever seen, in row order
            full = np.zeros(len(self._edges), dtype="<f4")
            full[self._rows_now] = arr
            arr = full
        if self._last[name] is None or not np.array_equal(arr, self._last[name]):
            arr.tofile(self._files[name])
            self._last[name] = arr
            self.snapshot_frames[name].append(self.frames)
            if name == "weights":
                self.weight_counts.append(len(arr))

    def set_input_image(self, image, label=None, index=None) -> None:
        """The input image for this run (e.g. one MNIST digit, uint8 rows x cols, 0-255)."""
        image = np.asarray(image, dtype=np.uint8)
        image.tofile(self.dir / "image.bin")
        self.meta["input_image"] = {
            "rows": int(image.shape[0]), "cols": int(image.shape[1]),
            "label": None if label is None else int(label), "index": index,
        }

    def add_frame_image(self, image, label=None, index=None) -> None:
        """The input image for the frame about to be recorded, when it changes every frame. Call once
        before each record()."""
        image = np.asarray(image, dtype=np.uint8)
        if "images" not in self._files:
            self._files["images"] = open(self.dir / "images.bin", "wb")
            self.meta["input_image"] = {"rows": int(image.shape[0]), "cols": int(image.shape[1]),
                                        "per_frame": True, "labels": [], "indices": []}
        image.tofile(self._files["images"])
        info = self.meta["input_image"]
        info["labels"].append(None if label is None else int(label))
        info["indices"].append(None if index is None else int(index))

    def record(self, resultant=None, collisions=None, extras=None) -> None:
        """Save one frame. collisions: impacts that happened on the way to this frame, as rows of
        (absolute time, time in frame, i, j, x, y, z, new connection 0/1). extras: {name: array} saved
        to <name>.bin, same dtype and shape every frame."""
        net = self.net
        self._track_edges()
        for name, arr in (extras or {}).items():
            arr = np.ascontiguousarray(arr)
            if name not in self._files:
                self._files[name] = open(self.dir / f"{name}.bin", "wb")
                self.extras[name] = {"dtype": arr.dtype.name, "shape": list(arr.shape)}
            arr.astype(arr.dtype.newbyteorder("<")).tofile(self._files[name])
        self.edge_counts.append(net.num_edges)
        if collisions:
            if "collisions" not in self._files:
                self._files["collisions"] = open(self.dir / "collisions.bin", "wb")
            np.asarray(collisions, dtype="<f4").reshape(-1, 8).tofile(self._files["collisions"])
            self.collision_count += len(collisions)
        if self.frames == 0 and resultant is not None:
            self.has_resultants = True
            self._files["resultants"] = open(self.dir / "resultants.bin", "wb")
        if self.has_resultants:
            if resultant is None:
                raise ValueError("this run records resultants, so every frame needs one")
            resultant.detach().cpu().numpy().astype("<f4").tofile(self._files["resultants"])
        net.positions.detach().cpu().numpy().astype("<f4").tofile(self._files["positions"])
        self._snapshot("weights", net.weights)
        self._snapshot("biases", net.biases)
        self.frames += 1

    def _track_edges(self) -> None:
        """Note connections that appeared or were pruned since the last frame."""
        net = self.net
        uids = net.uids().tolist()
        now = set(uids)
        for u, s, d in zip(uids, net.edge_src.tolist(), net.edge_dst.tolist()):
            if u not in self._row:
                self._row[u] = len(self._edges)
                self._edges.append((s, d))
                self._life.append([self.frames, -1])
        for u, row in self._row.items():
            if u not in now and self._life[row][1] == -1:
                self._life[row][1] = self.frames
        self._rows_now = np.array([self._row[u] for u in uids], dtype=np.int64)

    def close(self) -> None:
        for f in self._files.values():
            f.close()
        net = self.net
        np.array(self._edges, dtype="<u4").reshape(-1, 2).tofile(self.dir / "edges.bin")
        np.array(self._life, dtype="<i4").reshape(-1, 2).tofile(self.dir / "edge_life.bin")
        manifest = {
            "version": 1,
            "frames": self.frames,
            "nodes": net.num_nodes,
            "edges": len(self._edges),
            "edge_life": True,
            "edge_counts": self.edge_counts,
            "weight_frames": self.snapshot_frames["weights"],
            "weight_counts": self.weight_counts,
            "collisions": self.collision_count,
            "extras": self.extras,
            "bias_frames": self.snapshot_frames["biases"],
            "resultants": self.has_resultants,
            "bounds": list(net.space.bounds),
            "padding": list(net.space.padding),
            "layers": [{"rows": l.rows, "cols": l.cols, "kind": l.kind} for l in net.layers],
            "node_layer": net.node_layer.tolist(),
            "node_ids": net.node_ids,
            "bias_scale": net.mass_scale.tolist(),  # mass = abs(bias) / bias_scale (relative mass)
            **self.meta,
        }
        (self.dir / "manifest.json").write_text(json.dumps(manifest))

        write_index(self.dir.parent)


def write_index(runs_dir: Path) -> None:
    """runs/index.json lists every finished run on disk, so the viewer can offer a picker (deleted runs drop out)."""
    runs = sorted(d.name for d in runs_dir.iterdir() if (d / "manifest.json").exists())
    (runs_dir / "index.json").write_text(json.dumps(runs))
