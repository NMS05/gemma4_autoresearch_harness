"""Multiple-gravity-assist (MGA) trajectory model: the code that scores a trajectory, here and at grade time.

A mission is a sequence of planets, e.g. Earth-Venus-Venus-Earth-Jupiter-Saturn. A trajectory is the vector
    x = [t0, T1, ..., Tn]     t0: launch epoch in days since 2000-01-01 12:00 (MJD2000), Ti: flight time of leg i in days.
The spacecraft leaves planet 0 at t0 and meets planet i at t0 + T1 + ... + Ti. Between two planets it coasts on the
Sun-centred conic that connects them in the given time (Lambert's problem, prograde, less than one revolution).
At every intermediate planet the incoming and outgoing velocities generally differ by more than the planet's
gravity can supply for free, and the engine pays the rest. total_dv(x, mission) is the sum, in km/s, of
  - the launch: the speed relative to planet 0 at departure,
  - each flyby: flyby_dv(), the burn needed on top of an unpowered flyby no lower than the planet's safe radius,
  - the arrival: the periapsis burn that captures into an orbit with periapsis radius rp_km and eccentricity ecc
    around the last planet (or, if the mission has no "insertion", the relative speed at arrival).
Lower is better. Pure Python (math only), about 0.2 ms per evaluation of a 5-leg mission.
"""
import math

MU_SUN = 1.32712440018e11      # km^3/s^2
AU = 149597870.691             # km
DAY = 86400.0                  # s
DEG = math.pi / 180.0
SINGULAR = 1.0e6               # km/s, returned by total_dv where the model is singular

# name: (mu km^3/s^2, safe flyby radius km = closest allowed distance from the planet's centre)
PLANETS = {
    "mercury": (22032.0, 1.1 * 2440.0), "venus": (324859.0, 1.1 * 6052.0), "earth": (398600.4418, 1.1 * 6378.0),
    "mars": (42828.0, 1.1 * 3397.0), "jupiter": (126686534.0, 9.0 * 71492.0), "saturn": (37931187.0, 1.1 * 60330.0),
    "uranus": (5793939.0, 1.1 * 25362.0), "neptune": (6836529.0, 1.1 * 24622.0),
}

# JPL approximate Keplerian elements (Standish; valid 1800-2050): value at J2000 and rate per Julian century of
# a [AU], e, I [deg], mean longitude L [deg], longitude of perihelion [deg], longitude of the ascending node [deg].
ELEMENTS = {
    "mercury": ((0.38709927, 0.20563593, 7.00497902, 252.25032350, 77.45779628, 48.33076593),
                (0.00000037, 0.00001906, -0.00594749, 149472.67411175, 0.16047689, -0.12534081)),
    "venus": ((0.72333566, 0.00677672, 3.39467605, 181.97909950, 131.60246718, 76.67984255),
              (0.00000390, -0.00004107, -0.00078890, 58517.81538729, 0.00268329, -0.27769418)),
    "earth": ((1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0),
              (0.00000562, -0.00004392, -0.01294668, 35999.37244981, 0.32327364, 0.0)),
    "mars": ((1.52371034, 0.09339410, 1.84969142, -4.55343205, -23.94362959, 49.55953891),
             (0.00001847, 0.00007882, -0.00813131, 19140.30268499, 0.44441088, -0.29257343)),
    "jupiter": ((5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909),
                (-0.00011607, -0.00013253, -0.00183714, 3034.74612775, 0.21252668, 0.20469106)),
    "saturn": ((9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448),
               (-0.00125060, -0.00050991, 0.00193609, 1222.49362201, -0.41897216, -0.28867794)),
    "uranus": ((19.18916464, 0.04725744, 0.77263783, 313.23810451, 170.95427630, 74.01692503),
               (-0.00196176, -0.00004397, -0.00242939, 428.48202785, 0.40805281, 0.04240589)),
    "neptune": ((30.06992276, 0.00859048, 1.77004347, -55.12002969, 44.96476227, 131.78422574),
                (0.00026291, 0.00005105, 0.00035372, 218.45945325, -0.32241464, -0.00508664)),
}


def planet_state(name, t):
    """Heliocentric position [km] and velocity [km/s] of a planet at epoch t (MJD2000), ecliptic J2000 frame."""
    el0, rate = ELEMENTS[name]
    c = (t - 0.5) / 36525.0                               # the elements count from J2000 = 2000-01-01 12:00
    a, e, inc, L, lp, node = (el0[i] + rate[i] * c for i in range(6))
    a, inc, node = a * AU, inc * DEG, node * DEG
    w = lp * DEG - node                                    # argument of perihelion
    M = math.fmod((L - lp) * DEG, 2 * math.pi)             # mean anomaly
    E = M + e * math.sin(M)
    for _ in range(20):                                    # Kepler's equation, Newton
        dE = (E - e * math.sin(E) - M) / (1.0 - e * math.cos(E))
        E -= dE
        if abs(dE) < 1e-13:
            break
    b = a * math.sqrt(1.0 - e * e)
    n = math.sqrt(MU_SUN / a ** 3)
    xp, yp = a * (math.cos(E) - e), b * math.sin(E)        # position and velocity in the orbital plane
    Ed = n / (1.0 - e * math.cos(E))
    vxp, vyp = -a * math.sin(E) * Ed, b * math.cos(E) * Ed
    cw, sw, cn, sn, ci, si = math.cos(w), math.sin(w), math.cos(node), math.sin(node), math.cos(inc), math.sin(inc)
    r11, r12 = cw * cn - sw * sn * ci, -sw * cn - cw * sn * ci
    r21, r22 = cw * sn + sw * cn * ci, -sw * sn + cw * cn * ci
    r31, r32 = sw * si, cw * si
    return ((r11 * xp + r12 * yp, r21 * xp + r22 * yp, r31 * xp + r32 * yp),
            (r11 * vxp + r12 * vyp, r21 * vxp + r22 * vyp, r31 * vxp + r32 * vyp))


def _tof(x, lam):
    """Non-dimensional time of flight of the single-revolution Lambert arc with free parameter x (Izzo 2015)."""
    lam2, dist = lam * lam, abs(x - 1.0)
    if 0.01 < dist < 0.2:                                  # Lagrange's expression
        a = 1.0 / (1.0 - x * x)
        if a > 0:
            alfa, beta = 2.0 * math.acos(x), 2.0 * math.asin(math.sqrt(lam2 / a))
            beta = -beta if lam < 0 else beta
            return a * math.sqrt(a) * ((alfa - math.sin(alfa)) - (beta - math.sin(beta))) / 2.0
        alfa, beta = 2.0 * math.acosh(x), 2.0 * math.asinh(math.sqrt(-lam2 / a))
        beta = -beta if lam < 0 else beta
        return -a * math.sqrt(-a) * ((beta - math.sinh(beta)) - (alfa - math.sinh(alfa))) / 2.0
    E = x * x - 1.0
    z = math.sqrt(1.0 + lam2 * E)
    if dist < 0.01:                                        # Battin's series near the parabola
        eta = z - lam * x
        s1 = 0.5 * (1.0 - lam - x * eta)
        sj, cj, j = 1.0, 1.0, 0
        while abs(cj) > 1e-11:
            cj *= (3.0 + j) * (1.0 + j) / (2.5 + j) * s1 / (j + 1.0)
            sj += cj
            j += 1
        return (eta ** 3 * (4.0 / 3.0) * sj + 4.0 * lam * eta) / 2.0
    y, g = math.sqrt(abs(E)), x * z - lam * E              # Lancaster's expression
    d = math.acos(g) if E < 0 else math.log(y * (z - lam * x) + g)
    return (x - lam * z - d / y) / E


def lambert(r1, r2, tof, mu=MU_SUN):
    """Velocities (v1 at r1, v2 at r2) [km/s] of the prograde, less-than-one-revolution conic from r1 to r2 [km]
    in tof seconds. Prograde = counterclockwise seen from the north of the ecliptic, like the planets."""
    R1, R2 = math.sqrt(r1[0] ** 2 + r1[1] ** 2 + r1[2] ** 2), math.sqrt(r2[0] ** 2 + r2[1] ** 2 + r2[2] ** 2)
    c = math.sqrt((r2[0] - r1[0]) ** 2 + (r2[1] - r1[1]) ** 2 + (r2[2] - r1[2]) ** 2)
    s = (c + R1 + R2) / 2.0
    i1, i2 = (r1[0] / R1, r1[1] / R1, r1[2] / R1), (r2[0] / R2, r2[1] / R2, r2[2] / R2)
    h = (i1[1] * i2[2] - i1[2] * i2[1], i1[2] * i2[0] - i1[0] * i2[2], i1[0] * i2[1] - i1[1] * i2[0])
    hn = math.sqrt(h[0] ** 2 + h[1] ** 2 + h[2] ** 2)
    h = (h[0] / hn, h[1] / hn, h[2] / hn)
    lam2 = 1.0 - c / s
    lam = math.sqrt(lam2)
    cross = lambda a, b: (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])  # noqa: E731
    if h[2] < 0:                                           # transfer angle above 180 degrees
        lam, t1, t2 = -lam, cross(i1, h), cross(i2, h)
    else:
        t1, t2 = cross(h, i1), cross(h, i2)
    T = math.sqrt(2.0 * mu / s ** 3) * tof
    lam3 = lam * lam2
    T00, T1 = math.acos(lam) + lam * math.sqrt(1.0 - lam2), 2.0 / 3.0 * (1.0 - lam3)
    if T >= T00:                                           # starting guess
        x = -(T - T00) / (T - T00 + 4.0)
    elif T <= T1:
        x = T1 * (T1 - T) / (2.0 / 5.0 * (1.0 - lam2 * lam3) * T) + 1.0
    else:
        x = (T / T00) ** (0.69314718055994529 / math.log(T1 / T00)) - 1.0
    for _ in range(15):                                    # Householder iterations on x
        tx = _tof(x, lam)
        umx2 = 1.0 - x * x
        y = math.sqrt(1.0 - lam2 * umx2)
        dt = (3.0 * tx * x - 2.0 + 2.0 * lam3 * x / y) / umx2
        ddt = (3.0 * tx + 5.0 * x * dt + 2.0 * (1.0 - lam2) * lam3 / y ** 3) / umx2
        dddt = (7.0 * x * ddt + 8.0 * dt - 6.0 * (1.0 - lam2) * lam2 * lam3 * x / y ** 5) / umx2
        delta = tx - T
        step = delta * (dt * dt - delta * ddt / 2.0) / (dt * (dt * dt - delta * ddt) + dddt * delta * delta / 6.0)
        x -= step
        if abs(step) < 1e-9:
            break
    gamma, rho = math.sqrt(mu * s / 2.0), (R1 - R2) / c
    sigma = math.sqrt(1.0 - rho * rho)
    y = math.sqrt(1.0 - lam2 + lam2 * x * x)
    vr1 = gamma * ((lam * y - x) - rho * (lam * y + x)) / R1
    vr2 = -gamma * ((lam * y - x) + rho * (lam * y + x)) / R2
    vt = gamma * sigma * (y + lam * x)
    return (tuple(vr1 * i1[k] + vt / R1 * t1[k] for k in range(3)),
            tuple(vr2 * i2[k] + vt / R2 * t2[k] for k in range(3)))


def flyby_dv(v_in, v_out, mu, rp_safe):
    """Burn [km/s] that turns the planet-relative velocity v_in into v_out during a flyby that may not pass
    closer than rp_safe. An unpowered flyby keeps the relative speed and turns it by at most
    asin(1/e_in) + asin(1/e_out), with e = 1 + rp_safe * speed^2 / mu. Within that angle only the change of
    speed costs; beyond it the remaining turn is paid too."""
    a2, b2 = v_in[0] ** 2 + v_in[1] ** 2 + v_in[2] ** 2, v_out[0] ** 2 + v_out[1] ** 2 + v_out[2] ** 2
    a, b = math.sqrt(a2), math.sqrt(b2)
    cosang = (v_in[0] * v_out[0] + v_in[1] * v_out[1] + v_in[2] * v_out[2]) / (a * b)
    alpha = math.acos(max(-1.0, min(1.0, cosang)))
    alpha_max = math.asin(1.0 / (1.0 + a2 * rp_safe / mu)) + math.asin(1.0 / (1.0 + b2 * rp_safe / mu))
    if alpha <= alpha_max:
        return abs(b - a)
    return math.sqrt(max(0.0, a2 + b2 - 2.0 * a * b * math.cos(alpha - alpha_max)))


def legs(x, mission):
    """The pieces of total_dv: a list with the launch, each flyby and the arrival cost [km/s]."""
    seq = mission["sequence"]
    t, epochs = x[0], [x[0]]
    for T in x[1:]:
        t += T
        epochs.append(t)
    states = [planet_state(p, e) for p, e in zip(seq, epochs)]
    arcs = [lambert(states[i][0], states[i + 1][0], x[i + 1] * DAY) for i in range(len(seq) - 1)]
    rel = lambda v, i: (v[0] - states[i][1][0], v[1] - states[i][1][1], v[2] - states[i][1][2])  # noqa: E731
    norm = lambda v: math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)  # noqa: E731
    out = [norm(rel(arcs[0][0], 0))]
    for i in range(1, len(seq) - 1):
        mu, rp_safe = PLANETS[seq[i]]
        out.append(flyby_dv(rel(arcs[i - 1][1], i), rel(arcs[i][0], i), mu, rp_safe))
    vinf = norm(rel(arcs[-1][1], len(seq) - 1))
    ins = mission.get("insertion")
    if ins:
        mu = PLANETS[seq[-1]][0]
        vinf = math.sqrt(vinf ** 2 + 2.0 * mu / ins["rp_km"]) - math.sqrt(mu * (1.0 + ins["ecc"]) / ins["rp_km"])
    out.append(abs(vinf))
    return out


def total_dv(x, mission):
    """Total delta-v [km/s] of trajectory x = [t0, T1..Tn] for the mission. Lower is better.
    SINGULAR where the model has no value (e.g. a leg whose end points are exactly aligned with the Sun)."""
    try:
        return sum(legs(x, mission))
    except (ArithmeticError, ValueError):
        return SINGULAR


def valid(x, mission):
    """True if x is a list of finite floats of the right length inside the mission's bounds."""
    b = mission["bounds"]
    return (len(x) == len(b) and all(isinstance(v, float) and math.isfinite(v) for v in x)
            and all(lo <= v <= hi for v, (lo, hi) in zip(x, b)))
