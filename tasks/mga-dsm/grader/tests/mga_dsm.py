"""Gravity-assist trajectories with one deep-space manoeuvre per leg (MGA-1DSM): the code that scores a trajectory,
here and at grade time. Ephemeris and Lambert solver come from mga.py (same directory).

A mission is a sequence of planets, e.g. Earth-Venus-Venus-Earth-Jupiter-Saturn (ESA's Cassini2 problem). For n legs
the trajectory is the vector (the "direct" encoding of Izzo 2010, also used by pykep's mga_1dsm)
    x = [t0, u, v, vinf, eta1, T1,  beta2, rp2, eta2, T2,  ...,  beta_n, rp_n, eta_n, T_n]      (4n + 2 entries)
  t0     launch epoch, days since 2000-01-01 00:00 (MJD2000)
  u, v   direction of the launch excess velocity: theta = 2 pi u, phi = acos(2v - 1) - pi/2 (uniform on the sphere)
  vinf   launch excess speed relative to planet 0 [km/s]
  eta_i  where the manoeuvre of leg i happens, as a fraction of the leg's flight time
  T_i    flight time of leg i [days]
  beta_i, rp_i  the flyby at planet i-1 (the start of leg i): beta [rad] orients the flyby plane, rp is the closest
         distance from the planet's centre in planet radii. A flyby is unpowered: it turns the planet-relative
         velocity by the angle that rp gives, without changing its magnitude.
Each leg: after the flyby (or the launch) the spacecraft coasts on a Kepler orbit for eta_i T_i, fires the deep-space
manoeuvre, and then follows the Lambert arc (prograde, less than one revolution) that meets the next planet at the end
of the leg. total_dv(x, mission) in km/s is the sum of
  - the launch excess speed vinf,
  - every deep-space manoeuvre,
  - the arrival: the periapsis burn into the orbit (rp_km, ecc) around the last planet if the mission has an
    "insertion", otherwise the relative speed at arrival (a rendezvous).
Lower is better. Pure Python (math only).
"""
import math

from mga import DAY, MU_SUN, PLANETS, SINGULAR, lambert, planet_state

RADIUS = {"mercury": 2440.0, "venus": 6052.0, "earth": 6378.0, "mars": 3397.0, "jupiter": 71492.0, "saturn": 60330.0,
          "uranus": 25362.0, "neptune": 24622.0}   # km; PLANETS[name][1] is the safe flyby radius in km


def _stumpff(z):
    if z > 1e-8:
        s = math.sqrt(z)
        return (1.0 - math.cos(s)) / z, (s - math.sin(s)) / (s * z)
    if z < -1e-8:
        s = math.sqrt(-z)
        return (math.cosh(s) - 1.0) / -z, (math.sinh(s) - s) / (s * -z)
    return 0.5 - z / 24.0, 1.0 / 6.0 - z / 120.0


def propagate(r0, v0, dt, mu=MU_SUN):
    """Position [km] and velocity [km/s] after dt seconds on the Kepler orbit through (r0, v0): universal variables
    solved by the Laguerre-Conway iteration (robust where Newton is not), then Lagrange coefficients."""
    R0 = math.sqrt(r0[0] ** 2 + r0[1] ** 2 + r0[2] ** 2)
    V2 = v0[0] ** 2 + v0[1] ** 2 + v0[2] ** 2
    rv = (r0[0] * v0[0] + r0[1] * v0[1] + r0[2] * v0[2]) / math.sqrt(mu)
    alpha = 2.0 / R0 - V2 / mu                             # 1 / semi-major axis
    sq = math.sqrt(mu)
    if alpha > 1e-12:                                      # ellipse
        chi = sq * alpha * dt
    elif alpha < -1e-12:                                   # hyperbola: Vallado's starting value
        a = 1.0 / alpha
        chi = math.sqrt(-a) * math.log(-2.0 * mu * alpha * dt / (rv * sq + math.sqrt(-mu * a) * (1.0 - R0 * alpha)))
    else:                                                  # near-parabola
        chi = sq * dt / (10.0 * R0)
    for _ in range(100):                                   # Laguerre-Conway on the universal Kepler equation
        z = alpha * chi * chi
        C, S = _stumpff(z)
        F = rv * chi * chi * C + (1.0 - alpha * R0) * chi ** 3 * S + R0 * chi - sq * dt
        d1 = chi * chi * C + rv * chi * (1.0 - z * S) + R0 * (1.0 - z * C)       # dF/dchi = r
        d2 = rv * (1.0 - z * C) + (1.0 - alpha * R0) * chi * (1.0 - z * S)
        root = math.sqrt(abs(16.0 * d1 * d1 - 20.0 * F * d2))
        step = 5.0 * F / (d1 + root if d1 >= 0 else d1 - root)
        chi -= step
        if abs(step) < 1e-10 * max(1.0, abs(chi)):
            break
    z = alpha * chi * chi
    C, S = _stumpff(z)
    f = 1.0 - chi * chi * C / R0
    g = dt - chi ** 3 * S / sq
    r = tuple(f * r0[k] + g * v0[k] for k in range(3))
    R = math.sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2)
    fd = sq / (R * R0) * (alpha * chi ** 3 * S - chi)
    gd = 1.0 - chi * chi * C / R
    return r, tuple(fd * r0[k] + gd * v0[k] for k in range(3))


def flyby(v_in, v_pl, rp_km, beta, mu):
    """Heliocentric velocity after an unpowered flyby: the planet-relative velocity keeps its magnitude and turns by
    delta = 2 asin(1 / e), e = 1 + rp v^2 / mu, in the plane set by beta (the frame of pykep's fb_vout)."""
    w = (v_in[0] - v_pl[0], v_in[1] - v_pl[1], v_in[2] - v_pl[2])
    vinf = math.sqrt(w[0] ** 2 + w[1] ** 2 + w[2] ** 2)
    b1 = (w[0] / vinf, w[1] / vinf, w[2] / vinf)
    c = (b1[1] * v_pl[2] - b1[2] * v_pl[1], b1[2] * v_pl[0] - b1[0] * v_pl[2], b1[0] * v_pl[1] - b1[1] * v_pl[0])
    cn = math.sqrt(c[0] ** 2 + c[1] ** 2 + c[2] ** 2)
    b2 = (c[0] / cn, c[1] / cn, c[2] / cn)
    b3 = (b1[1] * b2[2] - b1[2] * b2[1], b1[2] * b2[0] - b1[0] * b2[2], b1[0] * b2[1] - b1[1] * b2[0])
    delta = 2.0 * math.asin(1.0 / (1.0 + rp_km * vinf * vinf / mu))
    cd, sd, cb, sb = math.cos(delta), math.sin(delta), math.cos(beta), math.sin(beta)
    return tuple(v_pl[k] + vinf * (cd * b1[k] + sd * cb * b2[k] + sd * sb * b3[k]) for k in range(3))


def legs(x, mission):
    """The pieces of total_dv [km/s]: the launch excess speed, one deep-space manoeuvre per leg, the arrival."""
    seq, n = mission["sequence"], len(mission["sequence"]) - 1
    T = [x[5 + 4 * i] for i in range(n)]
    states = [planet_state(p, x[0] + sum(T[:i])) for i, p in enumerate(seq)]
    theta, phi = 2.0 * math.pi * x[1], math.acos(2.0 * x[2] - 1.0) - math.pi / 2.0
    vl = (x[3] * math.cos(phi) * math.cos(theta), x[3] * math.cos(phi) * math.sin(theta), x[3] * math.sin(phi))
    v = tuple(states[0][1][k] + vl[k] for k in range(3))
    out = [x[3]]
    for i in range(n):
        if i > 0:                                          # unpowered flyby at planet i
            beta, rp, eta = x[2 + 4 * i], x[3 + 4 * i], x[4 + 4 * i]
            v = flyby(v_end, states[i][1], rp * RADIUS[seq[i]], beta, PLANETS[seq[i]][0])
        else:
            eta = x[4]
        r, v = propagate(states[i][0], v, eta * T[i] * DAY)
        v_dep, v_end = lambert(r, states[i + 1][0], (1.0 - eta) * T[i] * DAY)
        out.append(math.sqrt(sum((v_dep[k] - v[k]) ** 2 for k in range(3))))
    rel = math.sqrt(sum((v_end[k] - states[n][1][k]) ** 2 for k in range(3)))
    ins = mission.get("insertion")
    if ins:
        mu = PLANETS[seq[-1]][0]
        rel = abs(math.sqrt(rel ** 2 + 2.0 * mu / ins["rp_km"]) - math.sqrt(mu * (1.0 + ins["ecc"]) / ins["rp_km"]))
    out.append(rel)
    return out


def total_dv(x, mission):
    """Total delta-v [km/s] of trajectory x for the mission. Lower is better. SINGULAR where the model has no value."""
    try:
        return sum(legs(x, mission))
    except (ArithmeticError, ValueError):
        return SINGULAR


def valid(x, mission):
    """True if x is a list of finite floats of the right length inside the mission's bounds."""
    b = mission["bounds"]
    return (len(x) == len(b) and all(isinstance(v, float) and math.isfinite(v) for v in x)
            and all(lo <= v <= hi for v, (lo, hi) in zip(x, b)))
