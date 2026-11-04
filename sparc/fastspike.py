"""The lifelike neurons' whole look at an image, compiled: every tick forward, then the learning signal back through
every tick, each as one numba routine, instead of a dozen small PyTorch operations per tick that autograd then
retraces. Same model, same maths as realistic.tick (the slow path stays, and tests check the two agree): only how
it's run changes, so a learning step costs a few milliseconds instead of tens.

Per tick t, for every image b and neuron n (u = the voltage after the refractory hold, before the spike reset):
    a      = SYN_DECAY * i + incoming          incoming[n] = sum over connections e into n of s[t - delay_e][src_e] * eff_e
    vn     = V_REST + MEM_DECAY * (v - V_REST) + a + drive
    u      = V_RESET if resting else vn
    oc     = (u - V_REST) / GAP                (the answer neurons' charge, voltage readout)
    x      = (u - threshold - adapt) / GAP
    s      = 1 if x >= 0 and not resting       (backward: the surrogate 1 / (1 + SLOPE |x|)^2, 0 while resting)
    v      = V_RESET if s else u;  refractory, adaptation updated as in realistic.tick (outside the gradient)
The gradient flows back through v (not where a spike reset it or the refractory hold froze it), the synaptic current
i, the spikes (through the connections they travel down, and the activity rule's firing rates), and the readout.
"""

import numba
import numpy as np
import torch

from . import realistic as R


def _performance_cores() -> int:
    """Threads for the compiled ticks: one per performance core. Apple chips also have slower efficiency cores, and
    an evenly split batch then waits for them (measured: 6 threads faster than 8 on an M1 Pro)."""
    import subprocess
    try:
        n = int(subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True).stdout)
    except (OSError, ValueError):
        return numba.config.NUMBA_NUM_THREADS
    return max(1, min(n, numba.config.NUMBA_NUM_THREADS))


numba.set_num_threads(_performance_cores())


def by_source(src, dst, delay, eff, n):
    """The connections grouped by the neuron they leave (each neuron's run is ptr[n]:ptr[n + 1]), with where each
    one sits in the original order, so a spike walks only its own connections and gradients land back in place."""
    order = np.argsort(src, kind="stable")
    ptr = np.zeros(n + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(np.bincount(src, minlength=n))
    return ptr, dst[order], delay[order], eff[order], order


@numba.njit(parallel=True, fastmath=False, cache=True)
def _forward(drive, ptr, o_dst, o_delay, o_eff, max_delay, threshold, is_out, n_out, ticks, voltage_readout,
             voltage_scale, mem_decay, syn_decay, adapt_decay, v_rest, v_reset, v_peak, gap, refractory_ms, adapt_step):
    B, N = drive.shape
    R = max_delay + 1  # every delay is at least one tick, so a spike never lands in the tick being worked on
    # each image's ticks side by side in memory (B, T, N): every image is worked on by one thread, in order
    spikes = np.zeros((B, ticks, N), dtype=drive.dtype)
    resting = np.zeros((B, ticks, N), dtype=np.bool_)
    xs = np.zeros((B, ticks, N), dtype=drive.dtype)  # (u - level) / GAP, for the surrogate gradient
    out = np.zeros((B, n_out), dtype=drive.dtype)
    count = np.zeros((B, N), dtype=drive.dtype)  # spikes per image and neuron (whole numbers: exact)
    charge = np.zeros((ticks, N), dtype=drive.dtype)  # first image only (the viewer's)
    shown = np.zeros((ticks, N), dtype=drive.dtype)
    for b in numba.prange(B):
        v = np.full(N, v_rest, dtype=drive.dtype)
        i = np.zeros(N, dtype=drive.dtype)
        adapt = np.zeros(N, dtype=drive.dtype)
        refr = np.zeros(N, dtype=np.int64)
        ring = np.zeros((R, N), dtype=drive.dtype)  # input arriving at each of the next few ticks
        for t in range(ticks):
            slot = t % R
            for n in range(N):
                rest = refr[n] > 0
                i[n] = syn_decay * i[n] + ring[slot, n]
                vn = v_rest + mem_decay * (v[n] - v_rest) + i[n] + drive[b, n]
                u = v_reset if rest else vn
                level = threshold[n] + adapt[n]
                x = (u - level) / gap
                fired = (x >= 0) and not rest
                s = 1.0 if fired else 0.0
                spikes[b, t, n] = s
                count[b, n] += s
                resting[b, t, n] = rest
                xs[b, t, n] = x
                k = is_out[n]
                if k >= 0:  # the answer: average charge (voltage readout) or spike count
                    out[b, k] += voltage_scale * (u - v_rest) / gap / ticks if voltage_readout else s
                if b == 0:
                    c = (u - v_rest) / (level - v_rest)
                    charge[t, n] = 0.0 if c < 0 else (1.0 if c > 1 else c)
                    shown[t, n] = v_peak if fired else u
                v[n] = v_reset if fired else u
                if fired:
                    refr[n] = refractory_ms
                elif refr[n] > 0:
                    refr[n] -= 1
                adapt[n] = adapt_decay * adapt[n] + adapt_step * s
            # this tick's spikes travel down their own connections (most neurons are quiet on most ticks)
            for n in range(N):
                if spikes[b, t, n] > 0:
                    for k in range(ptr[n], ptr[n + 1]):
                        ring[(t + o_delay[k]) % R, o_dst[k]] += o_eff[k]
            ring[slot, :] = 0
    return spikes, resting, xs, out, count, charge, shown


@numba.njit(parallel=True, fastmath=False, cache=True)
def _backward(g_out, g_rates, spikes, resting, xs, ptr, o_dst, o_delay, o_eff, o_edge, max_delay, is_out,
               voltage_readout, mem_decay, syn_decay, gap, slope, voltage_scale, chunks):
    # the images are split into `chunks` runs of neighbouring images, one per thread, and every step works through a
    # chunk's images side by side: each connection is looked up once per tick for all of them, not once per image
    B, T, N = spikes.shape
    E = o_dst.shape[0]
    dt = spikes.dtype
    g_drive = np.zeros((B, N), dtype=dt)
    g_eff_c = np.zeros((chunks, E), dtype=dt)
    g_thr_c = np.zeros((chunks, N), dtype=dt)
    size = (B + chunks - 1) // chunks
    for c in numba.prange(chunks):
        b0 = c * size
        b1 = min(B, b0 + size)
        w = b1 - b0
        if w <= 0:
            continue
        ga = np.zeros((T + max_delay + 1, N, w), dtype=dt)  # adjoint of a at every tick, zero past the end
        gv = np.zeros((N, w), dtype=dt)  # adjoint of v after tick t (from tick t + 1)
        gs = np.zeros(w, dtype=dt)
        sp = np.zeros(w, dtype=dt)
        geff = np.zeros((E, w), dtype=dt)
        gthr = np.zeros((N, w), dtype=dt)
        for t in range(T - 1, -1, -1):
            for n in range(N):
                k_out = is_out[n]
                for j in range(w):
                    gs[j] = g_rates[b0 + j, n] / T
                    if not voltage_readout and k_out >= 0:
                        gs[j] += g_out[b0 + j, k_out]
                for j in range(w):
                    sp[j] = spikes[b0 + j, t, n]
                any_fired = False
                for j in range(w):
                    if sp[j] > 0:
                        any_fired = True
                        break
                # adjoint of this tick's spike, gathered from the targets it reaches d ticks later (already done)
                for k in range(ptr[n], ptr[n + 1]):
                    e = o_eff[k]
                    row = t + o_delay[k]
                    d = o_dst[k]
                    for j in range(w):
                        gs[j] += ga[row, d, j] * e
                    if any_fired:  # strength gradients only where a spike travelled
                        q = o_edge[k]
                        for j in range(w):
                            geff[q, j] += ga[row, d, j] * sp[j]
                for j in range(w):
                    rest = resting[b0 + j, t, n]
                    fired = spikes[b0 + j, t, n] > 0
                    x = xs[b0 + j, t, n]
                    qq = 1.0 + slope * abs(x)
                    sg = 0.0 if rest else 1.0 / (qq * qq)
                    gu = 0.0 if fired else gv[n, j]
                    if voltage_readout and k_out >= 0:
                        gu += g_out[b0 + j, k_out] * voltage_scale / T / gap
                    gx = gs[j] * sg
                    gu += gx / gap
                    gthr[n, j] -= gx / gap
                    gvn = 0.0 if rest else gu
                    g_drive[b0 + j, n] += gvn
                    ga[t, n, j] = gvn + syn_decay * ga[t + 1, n, j]
                    gv[n, j] = mem_decay * gvn
        for q in range(E):
            acc = 0.0
            for j in range(w):
                acc += geff[q, j]
            g_eff_c[c, q] = acc
        for n in range(N):
            acc = 0.0
            for j in range(w):
                acc += gthr[n, j]
            g_thr_c[c, n] = acc
    return g_drive, g_eff_c.sum(axis=0), g_thr_c.sum(axis=0)


class FastLook(torch.autograd.Function):
    """forward(drive, eff, threshold, ...) -> (answer, rates); backward gives drive, eff and threshold their gradients
    (the rest of the model, how drive and eff come from the weights, positions and pixels, stays in autograd).
    The spikes and the viewer's traces are left on ctx.look for the caller."""

    @staticmethod
    def forward(ctx, drive, eff, threshold, src, dst, delay, is_out, n_out, ticks, voltage_readout, slope):
        d = np.ascontiguousarray(drive.detach().cpu().numpy())
        e = eff.detach().cpu().numpy().astype(d.dtype)
        th = threshold.detach().cpu().numpy().astype(d.dtype)
        N = d.shape[1]
        ptr, o_dst, o_delay, o_eff, o_edge = by_source(src, dst, delay, e, N)
        max_delay = int(delay.max()) if len(delay) else 0
        spikes, resting, xs, out, count, charge, shown = _forward(
            d, ptr, o_dst, o_delay, o_eff, max_delay, th, is_out, n_out, ticks, voltage_readout, R.VOLTAGE_SCALE,
            R.MEM_DECAY, R.SYN_DECAY, R.ADAPT_DECAY, R.V_REST, R.V_RESET, R.V_PEAK, R.GAP, R.REFRACTORY, R.ADAPT_STEP)
        ctx.saved = (spikes, resting, xs, ptr, o_dst, o_delay, o_eff, o_edge, max_delay, is_out, voltage_readout,
                     slope, n_out)
        FastLook.last = (spikes, count, charge, shown)  # spikes (B, T, N): the caller turns them round if it needs to
        FastLook.xs = xs  # (B, T, N) (voltage - threshold) / GAP each tick: local learning's depolarisation gate
        return torch.from_numpy(out), torch.from_numpy(count / ticks)  # firing rates, exactly spikes.mean(axis=1)

    @staticmethod
    def backward(ctx, g_out, g_rates):
        spikes, resting, xs, ptr, o_dst, o_delay, o_eff, o_edge, max_delay, is_out, voltage_readout, slope, n_out = ctx.saved
        B, T, N = spikes.shape
        go = (np.ascontiguousarray(g_out.detach().numpy().astype(spikes.dtype)) if g_out is not None
              else np.zeros((B, n_out), dtype=spikes.dtype))
        gr = (np.ascontiguousarray(g_rates.detach().numpy().astype(spikes.dtype)) if g_rates is not None
              else np.zeros((B, N), dtype=spikes.dtype))
        g_drive, g_eff, g_thr = _backward(go, gr, spikes, resting, xs, ptr, o_dst, o_delay, o_eff, o_edge, max_delay,
                                          is_out, voltage_readout, R.MEM_DECAY, R.SYN_DECAY, R.GAP, slope,
                                          R.VOLTAGE_SCALE, numba.get_num_threads())
        return (torch.from_numpy(g_drive), torch.from_numpy(g_eff), torch.from_numpy(g_thr),
                None, None, None, None, None, None, None, None)
