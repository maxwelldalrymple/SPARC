"""Ion-channel neurons (owner, 2026-11-04: "the sodium, potassium, all the ion channels that actually make a neuron fire").

A Hodgkin-Huxley-type model of a regular-spiking cortical pyramidal neuron, with the published equations and constants
of Pospischil et al. 2008 (Biol. Cybern. 99: 427-441), built on Traub & Miles 1991:

    C dV/dt = I - g_Na m^3 h (V - E_Na) - g_Kd n^4 (V - E_K) - g_M p (V - E_K) - g_L (V - E_L)

  * fast sodium (m^3 h): opens within a fraction of a millisecond as V rises, then h shuts it: the spike's upstroke
  * delayed-rectifier potassium (n^4): opens more slowly and brings V back down, past rest: the after-dip
  * slow M-type potassium (p, time constant up to ~600 ms): builds up with firing: spike-frequency adaptation
  * leak: holds the resting voltage

Each gate x follows dx/dt = alpha_x(V) (1 - x) - beta_x(V) x (M: dp/dt = (p_inf(V) - p) / tau_p(V)). No threshold, no
reset, no refractory rule: the spike, its all-or-none size, the refractory period and the after-dip all come out of the
channels. Units: mV, ms, uA/cm^2, mS/cm^2, uF/cm^2 (C = 1, so a current of 1 uA/cm^2 moves V by 1 mV/ms).

Integration: gates by the exponential (Rush-Larsen) method, exact for each gate at fixed V over a step; V by forward
Euler; DT = 0.025 ms (40 steps per 1 ms tick). A spike is counted when V rises through SPIKE_AT (-20 mV).

Local learning's gate reads each tick's average voltage below the spike (capped at SUBTHRESHOLD_CAP), not V at
one instant.

Synaptic input and drive arrive as current (the same units the integrate-and-fire neuron uses as mV per ms), scaled by
INPUT_GAIN. Answer neurons stay passive integrators (they read out, they don't fire), as in local learning.
"""

import numba
import numpy as np

C_M = 1.0  # uF/cm^2
G_NA, G_KD, G_M, G_L = 50.0, 5.0, 0.07, 0.1  # mS/cm^2
E_NA, E_K, E_L = 50.0, -90.0, -70.0  # mV
V_T = -56.2  # mV: shifts the sodium / potassium rate curves (sets the firing threshold)
TAU_MAX = 608.0  # ms: the M current's slowest time constant
DT = 0.025  # ms per integration step
SPIKE_AT = -20.0  # mV: a spike is counted when V rises through this
INPUT_GAIN = 8.0  # uA/cm^2 per unit of input current (calibrated 2026-11-04: the image, not the bias, drives firing)
V_START = -70.0
# fast-spiking interneurons (Pospischil et al. 2008): stronger delayed rectifier, more leak, no M current
FS_G_KD, FS_G_L = 10.0, 0.15  # mS/cm^2
# synapse types (conductance-based): reversal potentials (mV) and decay time constants (ms)
E_AMPA, E_NMDA, E_GABA = 0.0, 0.0, -80.0
TAU_AMPA, TAU_NMDA, TAU_GABA = 5.0, 100.0, 10.0
MG_MM = 1.0  # extracellular magnesium, mM (NMDA block)
SYN_G = INPUT_GAIN / 60.0  # mS/cm^2 per unit of effective weight: ~the same current at rest (60 mV from E_AMPA)
NMDA_RATIO = 0.1  # NMDA conductance per AMPA (its 100 ms decay makes up the rest)
# short-term plasticity (Tsodyks & Markram 1997; Markram et al. 1998): use U, recovery and facilitation (ms)
U_E, TAU_REC_E = 0.5, 800.0  # excitatory: depressing
U_I, TAU_REC_I, TAU_FAC_I = 0.03, 100.0, 1000.0  # inhibitory: facilitating
# dendrites: two-compartment coupling (Pinsky & Rinzel 1994): conductance (mS/cm^2) and the soma's share of the area
G_C, P_SOMA = 2.1, 0.5
G_GAP = 0.05  # mS/cm^2 per gap junction (electrical synapse between nearby interneurons)
GAP_REACH = 150.0  # space units: interneurons closer than this are coupled
SUBTHRESHOLD_CAP = -40.0  # mV: the gate's voltage average counts the spike itself as this (just past threshold)
# gate rates depend on voltage alone, so they are tabulated once (as NEURON does): steady value and one-step decay
# every TABLE_STEP mV, linearly interpolated; spike times match the exact rates within 0.03 ms over 1 s
TABLE_LO, TABLE_HI, TABLE_STEP = -120.0, 80.0, 0.1  # mV


@numba.njit(cache=True, inline="always")
def _xexp(x, k):
    """x / (exp(x / k) - 1), finite at x = 0 (where it equals k)."""
    if abs(x) < 1e-6:
        return k
    return x / (np.exp(x / k) - 1.0)


@numba.njit(cache=True, inline="always")
def _rates(v, vt=V_T):
    """alpha and beta of m, h, n, and p_inf, tau_p at voltage v (Pospischil et al. 2008, Traub & Miles 1991)."""
    u = v - vt
    am = 0.32 * _xexp(-(u - 13.0), 4.0)  # -0.32 (u - 13) / (exp(-(u - 13) / 4) - 1)
    bm = 0.28 * _xexp(u - 40.0, 5.0)  # 0.28 (u - 40) / (exp((u - 40) / 5) - 1)
    ah = 0.128 * np.exp(-(u - 17.0) / 18.0)
    bh = 4.0 / (1.0 + np.exp(-(u - 40.0) / 5.0))
    an = 0.032 * _xexp(-(u - 15.0), 5.0)
    bn = 0.5 * np.exp(-(u - 10.0) / 40.0)
    p_inf = 1.0 / (1.0 + np.exp(-(v + 35.0) / 10.0))
    tau_p = TAU_MAX / (3.3 * np.exp((v + 35.0) / 20.0) + np.exp(-(v + 35.0) / 20.0))
    return am, bm, ah, bh, an, bn, p_inf, tau_p


@numba.njit(cache=True, inline="always")
def _gate(x, a, b, dt):
    """Rush-Larsen step: x relaxes exactly toward a / (a + b) with time constant 1 / (a + b) over dt."""
    s = a + b
    inf = a / s
    return inf + (x - inf) * np.exp(-s * dt)


@numba.njit(cache=True)
def steady_gates(v):
    am, bm, ah, bh, an, bn, p_inf, tau_p = _rates(v)
    return am / (am + bm), ah / (ah + bh), an / (an + bn), p_inf


@numba.njit(cache=True)
def gate_table(dt):
    """Rows of (m, h, n, p) steady values and (m, h, n, p) decay factors over dt, every TABLE_STEP mV."""
    size = int(round((TABLE_HI - TABLE_LO) / TABLE_STEP)) + 1
    table = np.empty((size, 8))
    for r in range(size):
        am, bm, ah, bh, an, bn, p_inf, tau_p = _rates(TABLE_LO + r * TABLE_STEP)
        table[r, 0], table[r, 1], table[r, 2], table[r, 3] = am / (am + bm), ah / (ah + bh), an / (an + bn), p_inf
        table[r, 4], table[r, 5] = np.exp(-(am + bm) * dt), np.exp(-(ah + bh) * dt)
        table[r, 6], table[r, 7] = np.exp(-(an + bn) * dt), np.exp(-dt / tau_p)
    return table


@numba.njit(cache=True)
def seed_noise(seed):
    np.random.seed(seed)


@numba.njit(cache=True, inline="always")
def _mg_block(v):
    """NMDA receptors' magnesium block (Jahr & Stevens 1990), [Mg2+] = MG_MM."""
    return 1.0 / (1.0 + MG_MM / 3.57 * np.exp(-0.062 * v))


@numba.njit(parallel=True, fastmath=False, cache=True)
def forward_hh(drive, ptr, o_dst, o_delay, o_eff, max_delay, is_out, n_out, ticks, voltage_scale, mem_decay,
               syn_decay, v_rest, gap, level_ref, input_gain, inhibitory, fast_spiking, conductance, stp, release_p,
               release_sites, noise_sd, dendrites, gj_ptr, gj_nbr, g_gap, use_table=False):
    """One look at the images with ion-channel neurons; returns what the integrate-and-fire engine returns
    (spikes, xs, out, count, charge, shown). Answer neurons (is_out >= 0) integrate passively, never fire.
    inhibitory (N bools): the neuron's synapses are GABA-A (with conductance) and facilitate (with stp);
    fast_spiking: inhibitory neurons are fast-spiking interneurons (FS channels, no M current); conductance: AMPA,
    NMDA (Mg-blocked) and GABA-A conductances instead of injected current; stp: Tsodyks-Markram short-term depression
    (excitatory) / facilitation (inhibitory); release_p: each delivery succeeds with this probability; release_sites: with n > 0 a connection is n
    contacts that each release with release_p (binomial, quantal size w / (n p), so the mean is w: Katz 1954); noise_sd:
    membrane noise, mV per sqrt(ms) (Langevin); dendrites: two compartments (Pinsky & Rinzel 1994): input and synapses
    land on a passive dendrite coupled to the soma (G_C, soma share P_SOMA), the channels sit on the soma; gj_ptr /
    gj_nbr (CSR) and g_gap: gap junctions, I = g_gap (V_other - V), from the other cell's voltage at the last tick's
    end (a 1 ms lag: the cells are stepped one after another)."""
    B, N = drive.shape
    R = max_delay + 1
    steps = int(round(1.0 / DT))
    spikes = np.zeros((B, ticks, N), dtype=drive.dtype)
    xs = np.zeros((B, ticks, N), dtype=drive.dtype)
    out = np.zeros((B, n_out), dtype=drive.dtype)
    count = np.zeros((B, N), dtype=drive.dtype)
    charge = np.zeros((ticks, N), dtype=drive.dtype)
    shown = np.zeros((ticks, N), dtype=drive.dtype)
    # per-neuron channel set: regular-spiking pyramidal cells, or fast-spiking interneurons (Pospischil et al. 2008)
    g_na = np.full(N, G_NA)
    g_kd = np.full(N, G_KD)
    g_m = np.full(N, G_M)
    g_l = np.full(N, G_L)
    for k in range(N):
        if fast_spiking and inhibitory[k]:
            g_kd[k], g_m[k], g_l[k] = FS_G_KD, 0.0, FS_G_L
    d_ampa, d_nmda, d_gaba = np.exp(-1.0 / TAU_AMPA), np.exp(-1.0 / TAU_NMDA), np.exp(-1.0 / TAU_GABA)
    rec_e, rec_i = 1.0 - np.exp(-1.0 / TAU_REC_E), 1.0 - np.exp(-1.0 / TAU_REC_I)
    fac_i = 1.0 - np.exp(-1.0 / TAU_FAC_I)
    noise_step = noise_sd * np.sqrt(DT)
    m0, h0, n0, p0 = steady_gates(V_START)
    table = gate_table(DT)
    last_row = table.shape[0] - 2
    for b in numba.prange(B):
        v = np.full(N, V_START)
        m = np.full(N, m0)
        h = np.full(N, h0)
        n = np.full(N, n0)
        p = np.full(N, p0)
        vd = np.full(N, V_START)  # dendrite voltage (with dendrites)
        v_prev = np.full(N, V_START)  # last tick's soma voltages (gap junctions)
        i = np.zeros(N)  # current-based synapses (and the answer neurons)
        ga = np.zeros(N)  # AMPA, NMDA, GABA-A conductances, mS/cm^2
        gn = np.zeros(N)
        gg = np.zeros(N)
        res = np.ones(N)  # Tsodyks-Markram: each sender's available resources x and use u
        use = np.empty(N)
        for k in range(N):
            use[k] = U_I if inhibitory[k] else U_E
        ring = np.zeros((R, N))  # signed input (current-based)
        ring_e = np.zeros((R, N))  # excitatory conductance arriving
        ring_i = np.zeros((R, N))  # inhibitory conductance arriving
        release = np.zeros(N)  # this tick's release from each sender (stp), relative to a fresh synapse
        for t in range(ticks):
            slot = t % R
            for k in range(N):
                i[k] = syn_decay * i[k] + ring[slot, k]
                if conductance:
                    ga[k] = d_ampa * ga[k] + SYN_G * ring_e[slot, k]
                    gn[k] = d_nmda * gn[k] + SYN_G * NMDA_RATIO * ring_e[slot, k]
                    gg[k] = d_gaba * gg[k] + SYN_G * ring_i[slot, k]
                j = is_out[k]
                if j >= 0:  # answer neuron: passive integrator (as the integrate-and-fire one with no threshold)
                    v[k] = v_rest + mem_decay * (v[k] - v_rest) + i[k] + drive[b, k]  # signed input (always current)
                    out[b, j] += voltage_scale * (v[k] - v_rest) / gap / ticks
                    xs[b, t, k] = (v[k] - level_ref) / gap
                    if b == 0:
                        shown[t, k] = v[k]
                    continue
                current = input_gain * ((0.0 if conductance else i[k]) + drive[b, k])  # uA/cm^2, held over the tick
                i_gap = 0.0
                for e in range(gj_ptr[k], gj_ptr[k + 1]):
                    i_gap += g_gap * (v_prev[gj_nbr[e]] - v_prev[k])
                fired = False
                vk, mk, hk, nk, pk = v[k], m[k], h[k], n[k], p[k]
                vdk = vd[k]
                v_sum = 0.0
                for _ in range(steps):
                    x = (vk - TABLE_LO) / TABLE_STEP
                    if use_table and 0.0 <= x < last_row:
                        row = int(x)
                        f = x - row
                        mi = table[row, 0] + f * (table[row + 1, 0] - table[row, 0])
                        hi = table[row, 1] + f * (table[row + 1, 1] - table[row, 1])
                        ni = table[row, 2] + f * (table[row + 1, 2] - table[row, 2])
                        pi = table[row, 3] + f * (table[row + 1, 3] - table[row, 3])
                        mk = mi + (mk - mi) * (table[row, 4] + f * (table[row + 1, 4] - table[row, 4]))
                        hk = hi + (hk - hi) * (table[row, 5] + f * (table[row + 1, 5] - table[row, 5]))
                        nk = ni + (nk - ni) * (table[row, 6] + f * (table[row + 1, 6] - table[row, 6]))
                        pk = pi + (pk - pi) * (table[row, 7] + f * (table[row + 1, 7] - table[row, 7]))
                    else:  # exact rates (default, or outside the table)
                        am, bm, ah, bh, an, bn, p_inf, tau_p = _rates(vk)
                        mk = _gate(mk, am, bm, DT)
                        hk = _gate(hk, ah, bh, DT)
                        nk = _gate(nk, an, bn, DT)
                        pk = p_inf + (pk - p_inf) * np.exp(-DT / tau_p)
                    i_ion = (g_na[k] * mk * mk * mk * hk * (vk - E_NA) + g_kd[k] * nk * nk * nk * nk * (vk - E_K)
                             + g_m[k] * pk * (vk - E_K) + g_l[k] * (vk - E_L))
                    if dendrites:  # synapses and input on the dendrite; the soma hears it through the coupling
                        i_d = G_L * (vdk - E_L) + G_C * (vdk - vk) / (1.0 - P_SOMA)
                        if conductance:
                            i_d += ga[k] * (vdk - E_AMPA) + gn[k] * _mg_block(vdk) * (vdk - E_NMDA) + gg[k] * (vdk - E_GABA)
                        vd_new = vdk + DT * (current - i_d) / C_M
                        i_ion += G_C * (vk - vdk) / P_SOMA
                        v_new = vk + DT * (i_gap - i_ion) / C_M
                        vdk = vd_new
                    else:
                        if conductance:
                            i_ion += ga[k] * (vk - E_AMPA) + gn[k] * _mg_block(vk) * (vk - E_NMDA) + gg[k] * (vk - E_GABA)
                        v_new = vk + DT * (current + i_gap - i_ion) / C_M
                    if noise_step > 0:
                        v_new += noise_step * np.random.standard_normal()
                    if vk < SPIKE_AT <= v_new:
                        fired = True
                    vk = v_new
                    v_sum += vk if vk < SUBTHRESHOLD_CAP else SUBTHRESHOLD_CAP
                v[k], m[k], h[k], n[k], p[k] = vk, mk, hk, nk, pk
                vd[k] = vdk
                s = 1.0 if fired else 0.0
                spikes[b, t, k] = s
                count[b, k] += s
                xs[b, t, k] = (v_sum / steps - level_ref) / gap
                if b == 0:
                    c = (vk - v_rest) / (level_ref - v_rest)
                    charge[t, k] = 0.0 if c < 0 else (1.0 if c > 1 else c)
                    shown[t, k] = vk
                # short-term plasticity: resources recover each ms; a spike uses some (and, facilitating, raises use)
                release[k] = 1.0
                if stp:
                    if inhibitory[k]:
                        res[k] += (1.0 - res[k]) * rec_i
                        use[k] += (U_I - use[k]) * fac_i
                        if fired:
                            use[k] += U_I * (1.0 - use[k])
                            r = use[k] * res[k]
                            res[k] -= r
                            release[k] = r / U_I
                    else:
                        res[k] += (1.0 - res[k]) * rec_e
                        if fired:
                            r = U_E * res[k]
                            res[k] -= r
                            release[k] = r / U_E
            for k in range(N):
                if spikes[b, t, k] > 0:
                    for e in range(ptr[k], ptr[k + 1]):
                        quanta = 1.0
                        if release_p < 1.0:
                            if release_sites > 0:  # several contacts per connection: failures average out
                                quanta = np.random.binomial(release_sites, release_p) / (release_sites * release_p)
                                if quanta == 0.0:
                                    continue
                            elif np.random.random() >= release_p:  # this vesicle release failed
                                continue
                        w = o_eff[e] * release[k] * quanta
                        if conductance and is_out[o_dst[e]] < 0:
                            if w >= 0:
                                ring_e[(t + o_delay[e]) % R, o_dst[e]] += w
                            else:
                                ring_i[(t + o_delay[e]) % R, o_dst[e]] -= w
                        else:
                            ring[(t + o_delay[e]) % R, o_dst[e]] += w
            v_prev[:] = v
            ring[slot, :] = 0
            ring_e[slot, :] = 0
            ring_i[slot, :] = 0
    return spikes, xs, out, count, charge, shown


def single_neuron(current: float, ms: float = 1000.0):
    """Voltage trace (every DT) of one neuron under a constant current (uA/cm^2): for checking the model."""
    v = V_START
    m, h, n, p = steady_gates(v)
    trace, spikes = [], []
    for step in range(int(ms / DT)):
        am, bm, ah, bh, an, bn, p_inf, tau_p = _rates(v)
        m, h, n = _gate(m, am, bm, DT), _gate(h, ah, bh, DT), _gate(n, an, bn, DT)
        p = p_inf + (p - p_inf) * np.exp(-DT / tau_p)
        i_ion = G_NA * m ** 3 * h * (v - E_NA) + G_KD * n ** 4 * (v - E_K) + G_M * p * (v - E_K) + G_L * (v - E_L)
        v_new = v + DT * (current - i_ion) / C_M
        if v < SPIKE_AT <= v_new:
            spikes.append(step * DT)
        v = v_new
        trace.append(v)
    return np.array(trace), np.array(spikes)
