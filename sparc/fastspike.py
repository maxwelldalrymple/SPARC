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


@numba.njit(parallel=True, fastmath=False, cache=True)
def _forward(drive, src, dst, delay, eff, threshold, is_out, n_out, ticks, voltage_readout, voltage_scale,
             mem_decay, syn_decay, adapt_decay, v_rest, v_reset, v_peak, gap, refractory_ms, adapt_step):
    B, N = drive.shape
    E = src.shape[0]
    # each image's ticks side by side in memory (B, T, N): every image is worked on by one thread, in order
    spikes = np.zeros((B, ticks, N), dtype=drive.dtype)
    resting = np.zeros((B, ticks, N), dtype=np.bool_)
    xs = np.zeros((B, ticks, N), dtype=drive.dtype)  # (u - level) / GAP, for the surrogate gradient
    out = np.zeros((B, n_out), dtype=drive.dtype)
    charge = np.zeros((ticks, N), dtype=drive.dtype)  # first image only (the viewer's)
    shown = np.zeros((ticks, N), dtype=drive.dtype)
    for b in numba.prange(B):
        v = np.full(N, v_rest, dtype=drive.dtype)
        i = np.zeros(N, dtype=drive.dtype)
        adapt = np.zeros(N, dtype=drive.dtype)
        refr = np.zeros(N, dtype=np.int64)
        inc = np.zeros(N, dtype=drive.dtype)
        for t in range(ticks):
            inc[:] = 0
            for e in range(E):
                d = delay[e]
                if t - d >= 0:
                    if spikes[b, t - d, src[e]] > 0:  # most neurons are quiet on most ticks
                        inc[dst[e]] += eff[e]
            for n in range(N):
                rest = refr[n] > 0
                i[n] = syn_decay * i[n] + inc[n]
                vn = v_rest + mem_decay * (v[n] - v_rest) + i[n] + drive[b, n]
                u = v_reset if rest else vn
                level = threshold[n] + adapt[n]
                x = (u - level) / gap
                fired = (x >= 0) and not rest
                s = 1.0 if fired else 0.0
                spikes[b, t, n] = s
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
    return spikes, resting, xs, out, charge, shown


@numba.njit(parallel=True, fastmath=False, cache=True)
def _backward(g_out, g_rates, spikes, resting, xs, src, dst, delay, eff, is_out, voltage_readout,
              mem_decay, syn_decay, gap, slope, voltage_scale):
    B, T, N = spikes.shape
    E = src.shape[0]
    g_drive = np.zeros((B, N), dtype=spikes.dtype)
    g_eff_b = np.zeros((B, E), dtype=spikes.dtype)  # per image, summed after (no races between threads)
    g_thr_b = np.zeros((B, N), dtype=spikes.dtype)
    for b in numba.prange(B):
        gs = np.zeros((T, N), dtype=spikes.dtype)  # adjoint of each tick's spikes, filled in from later ticks
        for t in range(T):
            for n in range(N):
                gs[t, n] = g_rates[b, n] / T
        if not voltage_readout:
            for t in range(T):
                for n in range(N):
                    if is_out[n] >= 0:
                        gs[t, n] += g_out[b, is_out[n]]
        gv = np.zeros(N, dtype=spikes.dtype)  # adjoint of v after tick t (from tick t + 1)
        ga_next = np.zeros(N, dtype=spikes.dtype)  # adjoint of a at tick t + 1
        ga = np.zeros(N, dtype=spikes.dtype)
        for t in range(T - 1, -1, -1):
            for n in range(N):
                rest = resting[b, t, n]
                fired = spikes[b, t, n] > 0
                x = xs[b, t, n]
                q = 1.0 + slope * abs(x)
                sg = 0.0 if rest else 1.0 / (q * q)
                gu = 0.0 if fired else gv[n]
                if voltage_readout and is_out[n] >= 0:
                    gu += g_out[b, is_out[n]] * voltage_scale / T / gap
                gx = gs[t, n] * sg
                gu += gx / gap
                g_thr_b[b, n] -= gx / gap
                gvn = 0.0 if rest else gu
                g_drive[b, n] += gvn
                ga[n] = gvn + syn_decay * ga_next[n]
                gv[n] = mem_decay * gvn
            # through the connections: incoming at tick t came from spikes d ticks earlier
            for e in range(E):
                d = delay[e]
                if t - d >= 0:
                    g = ga[dst[e]]
                    if spikes[b, t - d, src[e]] > 0:
                        g_eff_b[b, e] += g
                    gs[t - d, src[e]] += g * eff[e]
            for n in range(N):
                ga_next[n] = ga[n]
    return g_drive, g_eff_b.sum(axis=0), g_thr_b.sum(axis=0)


class FastLook(torch.autograd.Function):
    """forward(drive, eff, threshold, ...) -> (answer, rates); backward gives drive, eff and threshold their gradients
    (the rest of the model, how drive and eff come from the weights, positions and pixels, stays in autograd).
    The spikes and the viewer's traces are left on ctx.look for the caller."""

    @staticmethod
    def forward(ctx, drive, eff, threshold, src, dst, delay, is_out, n_out, ticks, voltage_readout, slope):
        d = np.ascontiguousarray(drive.detach().cpu().numpy())
        e = eff.detach().cpu().numpy().astype(d.dtype)
        th = threshold.detach().cpu().numpy().astype(d.dtype)
        spikes, resting, xs, out, charge, shown = _forward(
            d, src, dst, delay, e, th, is_out, n_out, ticks, voltage_readout, R.VOLTAGE_SCALE, R.MEM_DECAY,
            R.SYN_DECAY, R.ADAPT_DECAY, R.V_REST, R.V_RESET, R.V_PEAK, R.GAP, R.REFRACTORY, R.ADAPT_STEP)
        ctx.saved = (spikes, resting, xs, e, src, dst, delay, is_out, voltage_readout, slope, n_out)
        FastLook.last = (np.ascontiguousarray(spikes.transpose(1, 0, 2)), charge, shown)  # (T, B, N), as before
        return torch.from_numpy(out), torch.from_numpy(spikes.mean(axis=1))

    @staticmethod
    def backward(ctx, g_out, g_rates):
        spikes, resting, xs, e, src, dst, delay, is_out, voltage_readout, slope, n_out = ctx.saved
        B, T, N = spikes.shape
        go = (np.ascontiguousarray(g_out.detach().numpy().astype(spikes.dtype)) if g_out is not None
              else np.zeros((B, n_out), dtype=spikes.dtype))
        gr = (np.ascontiguousarray(g_rates.detach().numpy().astype(spikes.dtype)) if g_rates is not None
              else np.zeros((B, N), dtype=spikes.dtype))
        g_drive, g_eff, g_thr = _backward(go, gr, spikes, resting, xs, src, dst, delay, e, is_out, voltage_readout,
                                          R.MEM_DECAY, R.SYN_DECAY, R.GAP, slope, R.VOLTAGE_SCALE)
        return (torch.from_numpy(g_drive), torch.from_numpy(g_eff), torch.from_numpy(g_thr),
                None, None, None, None, None, None, None, None)
