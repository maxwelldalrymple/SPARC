"""The physical network: nodes with positions and biases, connections with weights."""

from dataclasses import dataclass, field

import torch


@dataclass
class LayerSpec:
    """One layer laid out as a y-z grid at its own x position."""

    rows: int  # nodes along y
    cols: int  # nodes along z
    kind: str = "hidden"  # "exposed", "hidden" or "output" (the pinned answer row)

    @property
    def size(self) -> int:
        return self.rows * self.cols


@dataclass
class SpaceSpec:
    """The vector space the nodes live in."""

    bounds: tuple[float, float, float] = (1000.0, 1000.0, 1000.0)
    padding: tuple[float, float, float] = (200.0, 200.0, 200.0)


@dataclass
class Network:
    layers: list[LayerSpec]
    space: SpaceSpec
    positions: torch.Tensor  # (N, 3) float32
    biases: torch.Tensor  # (N,) float32
    node_layer: torch.Tensor  # (N,) int64, layer index of each node
    edge_src: torch.Tensor  # (E,) int64, connection from
    edge_dst: torch.Tensor  # (E,) int64, connection to
    weights: torch.Tensor  # (E,) float32, one weight per connection
    node_ids: list[str] = field(default_factory=list)
    # each node's starting bias range (its +-bound at initialisation). Mass is measured relative to it,
    # so every layer has the same spread of light and heavy nodes. None = 1 for every node.
    bias_scale: torch.Tensor | None = None
    # a permanent id per connection (connections can be added and pruned during a run); None = 0..E-1
    edge_uid: torch.Tensor | None = None

    @property
    def num_nodes(self) -> int:
        return self.positions.shape[0]

    @property
    def num_edges(self) -> int:
        return self.edge_src.shape[0]

    @property
    def mass_scale(self) -> torch.Tensor:
        return self.bias_scale if self.bias_scale is not None else torch.ones(self.num_nodes)

    @property
    def pinned(self) -> torch.Tensor:
        """(N,) bool: nodes that never move (the output row)."""
        is_output = torch.tensor([layer.kind == "output" for layer in self.layers])
        return is_output[self.node_layer]

    def uids(self) -> torch.Tensor:
        """Each connection's permanent id. Connections appended without one (by older code paths)
        get fresh ids."""
        if self.edge_uid is None:
            self.edge_uid = torch.arange(self.num_edges)
        have = len(self.edge_uid)
        if have < self.num_edges:
            start = 0 if have == 0 else int(self.edge_uid.max()) + 1
            fresh = torch.arange(start, start + self.num_edges - have)
            self.edge_uid = fresh if have == 0 else torch.cat([self.edge_uid, fresh])
        return self.edge_uid

    def add_edges(self, src, dst, weights) -> None:
        uids = self.uids()
        start = int(uids.max()) + 1 if len(uids) else 0
        src, dst = torch.as_tensor(src, dtype=torch.int64), torch.as_tensor(dst, dtype=torch.int64)
        self.edge_src = torch.cat([self.edge_src, src])
        self.edge_dst = torch.cat([self.edge_dst, dst])
        self.weights = torch.cat([self.weights, torch.as_tensor(weights, dtype=self.weights.dtype)])
        self.edge_uid = torch.cat([uids, torch.arange(start, start + len(src))])

    def remove_edges(self, keep: torch.Tensor) -> None:
        """Keep only the connections where `keep` is True."""
        uids = self.uids()
        self.edge_src, self.edge_dst = self.edge_src[keep], self.edge_dst[keep]
        self.weights, self.edge_uid = self.weights[keep], uids[keep]


def _axis_positions(count: int, length: float, pad: float) -> torch.Tensor:
    """Evenly spread `count` points inside [pad, length - pad]; a single point sits in the middle."""
    if count == 1:
        return torch.tensor([length / 2])
    return torch.linspace(pad, length - pad, count)


def _node_id(layer: int, index: int) -> str:
    """Owner's naming scheme from the original code: letters for the node's place in its layer
    (A..Z, then AA..ZZ, AAA..), followed by the 0-based layer number. A0 is the first node of the
    first layer, B3 the second node of the fourth layer, AA0 the 27th node of the first layer."""
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return letters[index % 26] * (index // 26 + 1) + str(layer)


MNIST_PIXELS = 28 * 28


def init_bounds(fan_in: torch.Tensor) -> torch.Tensor:
    """Classical (PyTorch nn.Linear default) range for a node's random values: +-1/sqrt(fan_in),
    where fan_in is how many inputs feed the node. More inputs -> smaller starting values, so a
    node's total input stays about the same size however many connections it has."""
    return 1.0 / fan_in.clamp_min(1).float().sqrt()


def build_network(
    layers: list[LayerSpec],
    space: SpaceSpec | None = None,
    seed: int = 0,
    input_size: int = MNIST_PIXELS,
    outputs: int = 0,
    density: float | None = None,
    lateral: float | None = None,
) -> Network:
    """Lay out every layer as a grid and connect each layer to the next one.

    density None: fully connected. density 0 < d < 1: sparse and local, like real neurons - each possible
    connection exists with a probability that falls off with distance (proportional to exp(-distance /
    half the median distance)), scaled so about `density` of them exist. Every node keeps at least one
    connection in and one out, so signal can always get through.

    Weights and biases start random the way PyTorch recommends (nn.Linear's default): uniform in
    +-1/sqrt(fan_in), where fan_in is how many inputs feed the node (for a connection, the node it
    feeds into). The first layer is fed by the image pixels, input_size of them, through a normal
    dense layer, so its biases start in the smallest range.

    outputs > 0 adds the answer row: a 1 x outputs row of nodes named "0", "1", ... (one per class,
    e.g. digits 0-9), pinned to the right wall at mid height and spread left to right along z, each
    connected to every node of the last layer. They never move, so you can see which answer the
    network picks.
    """
    space = space or SpaceSpec()
    gen = torch.Generator().manual_seed(seed)
    bx, by, bz = space.bounds
    px, py, pz = space.padding

    xs = _axis_positions(len(layers), bx, px)  # the output row is extra, so spacing is unchanged
    if outputs > 0:
        layers = [*layers, LayerSpec(1, outputs, "output")]
    positions, node_layer, node_ids, layer_starts = [], [], [], []
    for li, layer in enumerate(layers):
        layer_starts.append(sum(len(p) for p in positions))
        ys = _axis_positions(layer.rows, by, py)
        zs = _axis_positions(layer.cols, bz, pz)
        # numbered from the bottom left, along a row (z) first, then up a row (y):
        # node number = y_index * cols + z_index
        grid_y, grid_z = torch.meshgrid(ys, zs, indexing="ij")
        x = bx if layer.kind == "output" else float(xs[li])  # output row glued to the right wall
        pts = torch.stack([torch.full((layer.size,), x), grid_y.flatten(), grid_z.flatten()], dim=1)
        positions.append(pts)
        node_layer.append(torch.full((layer.size,), li, dtype=torch.int64))
        if layer.kind == "output":
            node_ids.extend(str(i) for i in range(layer.size))  # named by the answer: 0, 1, ... 9
        else:
            node_ids.extend(_node_id(li, i) for i in range(layer.size))

    all_positions = torch.cat(positions).float()
    src, dst = [], []
    for li in range(len(layers) - 1):
        a = torch.arange(layers[li].size) + layer_starts[li]
        b = torch.arange(layers[li + 1].size) + layer_starts[li + 1]
        grid_a, grid_b = torch.meshgrid(a, b, indexing="ij")
        if density is not None and density < 1:
            keep = sparse_by_distance(all_positions[a], all_positions[b], density, gen)
            grid_a, grid_b = grid_a[keep], grid_b[keep]
        src.append(grid_a.flatten())
        dst.append(grid_b.flatten())
    # lateral: connections within each layer too (as in cortex), about `lateral` of the pairs, nearest likeliest;
    # their pull holds a layer together, so its edge nodes aren't pushed outward by the rest of it
    for li in range(len(layers)) if lateral else []:
        if layers[li].kind == "output":
            continue
        a = torch.arange(layers[li].size) + layer_starts[li]
        keep = lateral_by_distance(all_positions[a], lateral, gen)
        grid_a, grid_b = torch.meshgrid(a, a, indexing="ij")
        src.append(grid_a[keep])
        dst.append(grid_b[keep])

    edge_src = torch.cat(src) if src else torch.empty(0, dtype=torch.int64)
    edge_dst = torch.cat(dst) if dst else torch.empty(0, dtype=torch.int64)
    num_nodes = sum(layer.size for layer in layers)

    fan_in = torch.zeros(num_nodes, dtype=torch.int64).index_add_(
        0, edge_dst, torch.ones_like(edge_dst)
    )
    fan_in[: layers[0].size] = input_size  # first layer: fed by every pixel
    node_bound = init_bounds(fan_in)

    def uniform(bound):  # random in [-bound, bound)
        return (torch.rand(bound.shape, generator=gen) * 2 - 1) * bound

    return Network(
        layers=layers,
        space=space,
        positions=all_positions,
        biases=uniform(node_bound),
        node_layer=torch.cat(node_layer),
        edge_src=edge_src,
        edge_dst=edge_dst,
        weights=uniform(node_bound[edge_dst]),
        node_ids=node_ids,
        bias_scale=node_bound.float(),
    )


def lateral_by_distance(p: torch.Tensor, density: float, gen) -> torch.Tensor:
    """(n, n) bool: connections between the nodes of one layer, nearer pairs likelier (as in sparse_by_distance),
    about `density` of all pairs, never a node to itself."""
    d = torch.cdist(p, p)
    off = ~torch.eye(len(p), dtype=torch.bool)
    w = torch.exp(-d / (0.5 * d[off].median().clamp_min(1e-6))) * off
    prob = (density * w / w[off].mean()).clamp(max=1.0)
    return torch.rand(prob.shape, generator=gen) < prob


def sparse_by_distance(pa: torch.Tensor, pb: torch.Tensor, density: float, gen) -> torch.Tensor:
    """(len(pa), len(pb)) bool: which connections from nodes at pa to nodes at pb exist. Nearer pairs
    are much likelier (exp(-d / half the median d): strongly local, like cortex); about `density` of all
    pairs; every row and column keeps one."""
    d = torch.cdist(pa, pb)
    w = torch.exp(-d / (0.5 * d.median().clamp_min(1e-6)))
    p = (density * w / w.mean()).clamp(max=1.0)
    keep = torch.rand(p.shape, generator=gen) < p
    nearest_b = d.argmin(dim=1)  # no node without an outgoing connection ...
    keep[torch.arange(len(pa)), nearest_b] = True
    nearest_a = d.argmin(dim=0)  # ... or without an incoming one
    keep[nearest_a, torch.arange(len(pb))] = True
    return keep


def default_layers() -> list[LayerSpec]:
    """Exposed 5x5 in, three hidden 6x6, exposed 5x5 last layer (feeds the output row when there is one)."""
    return [
        LayerSpec(5, 5, "exposed"),
        LayerSpec(6, 6, "hidden"),
        LayerSpec(6, 6, "hidden"),
        LayerSpec(6, 6, "hidden"),
        LayerSpec(5, 5, "exposed"),
    ]
