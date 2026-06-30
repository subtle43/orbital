"""
ORBITAL — physics engine (pure Python, no rendering dependencies).

Restricted three-body problem in full 3D. Earth is fixed at the origin; the
Moon travels its real circular orbit in the ecliptic (z = 0) plane. The
spacecraft moves in genuine 3D space and feels gravity from BOTH bodies at
once, so inclined orbits, plane changes, lunar capture, free-returns and
slingshots all emerge from the integration.

  * Integrator : 4th-order Runge-Kutta (unrolled for speed), adaptive sub-steps
  * Propulsion : thrust + mass flow  ->  Tsiolkovsky rocket equation
  * Atmosphere : exponential density model  ->  real aerodynamic drag on Earth

Coordinate convention: z is the out-of-plane (polar) axis, so inclination is
measured from the z = 0 ecliptic.  All units are SI.
"""

import math

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
G  = 6.674e-11
G0 = 9.80665


class Body:
    __slots__ = ("name", "mass", "radius")

    def __init__(self, name, mass, radius):
        self.name = name
        self.mass = mass
        self.radius = radius


EARTH = Body("Earth", 5.972e24, 6.371e6)
MOON  = Body("Moon",  7.342e22, 1.737e6)

MU_E = G * EARTH.mass
MU_M = G * MOON.mass

MOON_DIST   = 3.844e8
MOON_PERIOD = 27.321661 * 86400.0
MOON_OMEGA  = 2.0 * math.pi / MOON_PERIOD
MOON_SOI    = MOON_DIST * (MOON.mass / EARTH.mass) ** 0.4

ATM_RHO0 = 1.225
ATM_H    = 8500.0
ATM_TOP  = 140000.0
SHIP_CDA = 4.0

TURN_RATE = 1.0
WARPS = [1, 2, 5, 10, 50, 100, 1000, 10000, 100000]

# Sub-step / prediction budgets (tuned for real-time Python).
MAX_SUBSTEPS = 220
PRED_STEPS   = 420

PAYLOAD_MASS = 4000.0


def make_stages():
    """Bottom -> top. ~16 km/s total dv: comfortably covers pad -> LEO -> TLI ->
    lunar-orbit insertion (~13.3 km/s) with ~2.7 km/s margin. Kerolox booster
    (Isp 300) + hydrolox upper stages (Isp 400/440), like real Moon rockets."""
    return [
        dict(name="Booster",   dry=20000.0, fuel_max=400000.0, thrust=1.2e7, isp=300.0),
        dict(name="2nd Stage", dry=6000.0,  fuel_max=130000.0, thrust=2.0e6, isp=400.0),
        dict(name="TLI Stage", dry=4000.0,  fuel_max=50000.0,  thrust=3.4e5, isp=440.0),
    ]


# --------------------------------------------------------------------------
# Vector helpers (3-tuples)
# --------------------------------------------------------------------------
def vadd(a, b):   return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def vsub(a, b):   return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def vscl(a, s):   return (a[0] * s, a[1] * s, a[2] * s)
def vdot(a, b):   return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
def vlen(a):      return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
def vdist(a, b):  return vlen(vsub(a, b))
def vcross(a, b):
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def vnorm(a):
    l = vlen(a)
    return (a[0] / l, a[1] / l, a[2] / l) if l > 1e-12 else (0.0, 0.0, 0.0)


def clamp(x, a, b):
    return a if x < a else b if x > b else x


def vrot(v, k, ang):
    """Rodrigues rotation of v about unit axis k by angle ang."""
    c = math.cos(ang)
    s = math.sin(ang)
    d = vdot(k, v)
    cx = vcross(k, v)
    omc = 1.0 - c
    return (v[0] * c + cx[0] * s + k[0] * d * omc,
            v[1] * c + cx[1] * s + k[1] * d * omc,
            v[2] * c + cx[2] * s + k[2] * d * omc)


# --------------------------------------------------------------------------
# Physics core
# --------------------------------------------------------------------------
def moon_state(t, angle0):
    th = angle0 + MOON_OMEGA * t
    c = math.cos(th)
    s = math.sin(th)
    pos = (MOON_DIST * c, MOON_DIST * s, 0.0)
    vel = (-MOON_DIST * MOON_OMEGA * s, MOON_DIST * MOON_OMEGA * c, 0.0)
    return pos, vel, th


def grav_accel(pos, t, angle0):
    rE = vlen(pos)
    rE3 = rE * rE * rE
    ax = -MU_E * pos[0] / rE3
    ay = -MU_E * pos[1] / rE3
    az = -MU_E * pos[2] / rE3
    mp, _, _ = moon_state(t, angle0)
    dx = pos[0] - mp[0]
    dy = pos[1] - mp[1]
    dz = pos[2] - mp[2]
    rM = math.sqrt(dx * dx + dy * dy + dz * dz)
    rM3 = rM * rM * rM
    ax -= MU_M * dx / rM3
    ay -= MU_M * dy / rM3
    az -= MU_M * dz / rM3
    return (ax, ay, az)


def drag_accel(pos, vel, mass):
    h = vlen(pos) - EARTH.radius
    if h < 0.0 or h > ATM_TOP:
        return (0.0, 0.0, 0.0)
    sp = vlen(vel)
    if sp < 1e-6:
        return (0.0, 0.0, 0.0)
    rho = ATM_RHO0 * math.exp(-h / ATM_H)
    k = 0.5 * rho * sp * SHIP_CDA / mass   # * sp (not sp^2): the extra |v| is in vel below
    return (-k * vel[0], -k * vel[1], -k * vel[2])


def _accel(px, py, pz, vx, vy, vz, t, angle0, tx, ty, tz, drag, mass):
    """Total acceleration (gravity + constant thrust + optional drag). Inlined
    for the RK4 hot loop."""
    rE = math.sqrt(px * px + py * py + pz * pz)
    rE3 = rE * rE * rE
    ax = -MU_E * px / rE3 + tx
    ay = -MU_E * py / rE3 + ty
    az = -MU_E * pz / rE3 + tz
    th = angle0 + MOON_OMEGA * t
    mx = MOON_DIST * math.cos(th)
    my = MOON_DIST * math.sin(th)
    dx = px - mx
    dy = py - my
    dz = pz
    rM = math.sqrt(dx * dx + dy * dy + dz * dz)
    rM3 = rM * rM * rM
    ax -= MU_M * dx / rM3
    ay -= MU_M * dy / rM3
    az -= MU_M * dz / rM3
    if drag:
        h = rE - EARTH.radius
        if 0.0 <= h <= ATM_TOP:
            sp = math.sqrt(vx * vx + vy * vy + vz * vz)
            if sp > 1e-6:
                rho = ATM_RHO0 * math.exp(-h / ATM_H)
                k = 0.5 * rho * sp * SHIP_CDA / mass
                ax -= k * vx
                ay -= k * vy
                az -= k * vz
    return ax, ay, az


def rk4(y, t, dt, angle0, thrust, drag, mass):
    """One RK4 step of state y = (x,y,z, vx,vy,vz)."""
    tx, ty, tz = thrust
    x, yy, z, vx, vy, vz = y

    a1x, a1y, a1z = _accel(x, yy, z, vx, vy, vz, t, angle0, tx, ty, tz, drag, mass)
    h = dt * 0.5
    x2 = x + vx * h; y2 = yy + vy * h; z2 = z + vz * h
    vx2 = vx + a1x * h; vy2 = vy + a1y * h; vz2 = vz + a1z * h

    a2x, a2y, a2z = _accel(x2, y2, z2, vx2, vy2, vz2, t + h, angle0, tx, ty, tz, drag, mass)
    x3 = x + vx2 * h; y3 = yy + vy2 * h; z3 = z + vz2 * h
    vx3 = vx + a2x * h; vy3 = vy + a2y * h; vz3 = vz + a2z * h

    a3x, a3y, a3z = _accel(x3, y3, z3, vx3, vy3, vz3, t + h, angle0, tx, ty, tz, drag, mass)
    x4 = x + vx3 * dt; y4 = yy + vy3 * dt; z4 = z + vz3 * dt
    vx4 = vx + a3x * dt; vy4 = vy + a3y * dt; vz4 = vz + a3z * dt

    a4x, a4y, a4z = _accel(x4, y4, z4, vx4, vy4, vz4, t + dt, angle0, tx, ty, tz, drag, mass)

    s = dt / 6.0
    return (
        x  + s * (vx + 2 * vx2 + 2 * vx3 + vx4),
        yy + s * (vy + 2 * vy2 + 2 * vy3 + vy4),
        z  + s * (vz + 2 * vz2 + 2 * vz3 + vz4),
        vx + s * (a1x + 2 * a2x + 2 * a3x + a4x),
        vy + s * (a1y + 2 * a2y + 2 * a3y + a4y),
        vz + s * (a1z + 2 * a2z + 2 * a3z + a4z),
    )


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------
HOLD_NAMES = {
    "off": "OFF", "prograde": "PROGRADE", "retrograde": "RETROGRADE",
    "radialout": "RADIAL-OUT", "radialin": "RADIAL-IN",
    "normal": "NORMAL", "antinormal": "ANTI-NORM", "target": "-> MOON",
}


class Sim:
    def __init__(self):
        self.keys = dict(thr_up=False, thr_down=False, pitch=0, yaw=0, roll=0)
        self.last_scenario = "pad"
        self.message = ""
        self.message_until = 0.0
        self.load_scenario("pad")

    # -- vehicle -----------------------------------------------------------
    def ship_mass(self):
        m = PAYLOAD_MASS
        for i in range(self.cur, len(self.stages)):
            m += self.stages[i]["dry"] + self.fuel[i]
        return m

    def cur_stage(self):
        return self.stages[self.cur] if self.cur < len(self.stages) else None

    @staticmethod
    def burn_rate(stg):
        return stg["thrust"] / (stg["isp"] * G0)

    def total_delta_v(self):
        g = MU_E / (EARTH.radius * EARTH.radius)
        rows, total = [], 0.0
        for i, s in enumerate(self.stages):
            m0 = PAYLOAD_MASS + sum(self.stages[k]["dry"] + self.stages[k]["fuel_max"]
                                    for k in range(i, len(self.stages)))
            mf = m0 - s["fuel_max"]
            dv = s["isp"] * G0 * math.log(m0 / mf)
            total += dv
            rows.append((s["name"], dv, s["thrust"] / (m0 * g)))
        return total, rows

    # -- orbital elements --------------------------------------------------
    def orbit_info(self):
        mp, mv, _ = moon_state(self.t, self.angle0)
        in_moon = vdist(self.pos, mp) < MOON_SOI
        body = MOON if in_moon else EARTH
        bpos = mp if in_moon else (0.0, 0.0, 0.0)
        bvel = mv if in_moon else (0.0, 0.0, 0.0)
        mu = MU_M if in_moon else MU_E
        br = body.radius

        r_ = vsub(self.pos, bpos)
        v_ = vsub(self.vel, bvel)
        r = vlen(r_)
        v = vlen(v_)
        energy = v * v / 2.0 - mu / r
        a = -mu / (2.0 * energy)
        h_ = vcross(r_, v_)
        h = vlen(h_)
        c = v * v - mu / r
        rv = vdot(r_, v_)
        evec = vscl(vsub(vscl(r_, c), vscl(v_, rv)), 1.0 / mu)
        e = vlen(evec)
        inc = math.acos(clamp(h_[2] / h, -1.0, 1.0)) if h > 1e-9 else 0.0
        bound = energy < 0.0
        ra = a * (1.0 + e)
        rp = a * (1.0 - e)
        period = 2.0 * math.pi * math.sqrt(a * a * a / mu) if bound else math.inf
        rhat = vnorm(r_)
        vradial = vdot(v_, rhat)

        t_apo = math.inf
        if bound and e < 1.0:
            cos_nu = clamp((a * (1 - e * e) / r - 1.0) / (e or 1e-9), -1.0, 1.0)
            nu = math.acos(cos_nu)
            if vradial < 0:
                nu = 2 * math.pi - nu
            ecc_anom = 2 * math.atan2(math.sqrt(1 - e) * math.sin(nu / 2),
                                      math.sqrt(1 + e) * math.cos(nu / 2))
            mean_anom = ecc_anom - e * math.sin(ecc_anom)
            if mean_anom < 0:
                mean_anom += 2 * math.pi
            dM = math.pi - mean_anom
            if dM < 0:
                dM += 2 * math.pi
            t_apo = dM / (2 * math.pi) * period

        return dict(
            body_name=body.name, mu=mu, br=br, bpos=bpos, bvel=bvel,
            r_=r_, v_=v_, r=r, v=v, energy=energy, a=a, e=e, bound=bound,
            ra=ra, rp=rp, apo_alt=ra - br, peri_alt=rp - br, period=period,
            alt=r - br, vradial=vradial, t_apo=t_apo, inc=inc,
            prograde=vnorm(v_), normal=vnorm(h_), radial=rhat,
            moon_pos=mp, moon_vel=mv,
        )

    # -- attitude ----------------------------------------------------------
    def _orthonormalize(self):
        self.fwd = vnorm(self.fwd)
        self.up = vnorm(vsub(self.up, vscl(self.fwd, vdot(self.fwd, self.up))))
        if vlen(self.up) < 1e-6:
            ref = (0.0, 0.0, 1.0) if abs(self.fwd[2]) < 0.9 else (1.0, 0.0, 0.0)
            self.up = vnorm(vcross(self.fwd, ref))

    def desired_dir(self, mode, info):
        if mode == "prograde":   return info["prograde"]
        if mode == "retrograde": return vscl(info["prograde"], -1)
        if mode == "radialout":  return info["radial"]
        if mode == "radialin":   return vscl(info["radial"], -1)
        if mode == "normal":     return info["normal"]
        if mode == "antinormal": return vscl(info["normal"], -1)
        if mode == "target":     return vnorm(vsub(info["moon_pos"], self.pos))
        return None

    def update_attitude(self, dt, info):
        k = self.keys
        if k["pitch"] or k["yaw"] or k["roll"]:
            right = vnorm(vcross(self.fwd, self.up))
            if k["pitch"]:
                a = k["pitch"] * TURN_RATE * dt
                self.fwd = vrot(self.fwd, right, a)
                self.up = vrot(self.up, right, a)
            if k["yaw"]:
                self.fwd = vrot(self.fwd, self.up, k["yaw"] * TURN_RATE * dt)
            if k["roll"]:
                self.up = vrot(self.up, self.fwd, k["roll"] * TURN_RATE * dt)
            self._orthonormalize()
            self.hold = "off"
            return
        if self.hold == "off":
            return
        target = self.desired_dir(self.hold, info)
        if target is None:
            return
        d = clamp(vdot(self.fwd, target), -1.0, 1.0)
        ang = math.acos(d)
        if ang < 1e-4:
            return
        axis = vcross(self.fwd, target)
        if vlen(axis) < 1e-8:
            axis = vnorm(vcross(self.fwd, self.up))
        axis = vnorm(axis)
        step = min(ang, TURN_RATE * dt)
        self.fwd = vrot(self.fwd, axis, step)
        self.up = vrot(self.up, axis, step)
        self._orthonormalize()

    def update_throttle(self, dt):
        if self.crashed:
            self.throttle = 0.0
            return
        if self.keys["thr_up"]:
            self.throttle = clamp(self.throttle + 0.6 * dt, 0.0, 1.0)
        if self.keys["thr_down"]:
            self.throttle = clamp(self.throttle - 0.6 * dt, 0.0, 1.0)

    # -- integration -------------------------------------------------------
    def _contact(self, body, bpos, bvel):
        rel = vsub(self.pos, bpos)
        d = vlen(rel)
        if d >= body.radius:
            return
        rhat = vscl(rel, 1.0 / d)
        sp = vlen(vsub(self.vel, bvel))
        self.pos = vadd(bpos, vscl(rhat, body.radius))
        if sp > 12.0 and not self.crashed:
            self.crashed = True
            self.throttle = 0.0
            self.vel = bvel
            self.set_message("CRASHED into %s at %.0f m/s - press Backspace to restart" % (body.name, sp), 8)
        else:
            self.landed = True
            self.landed_body = body.name
            self.vel = bvel

    def _physics_step(self, dt, thrust, burning):
        self.landed = False
        mass = self.ship_mass()
        y = (self.pos[0], self.pos[1], self.pos[2],
             self.vel[0], self.vel[1], self.vel[2])
        y = rk4(y, self.t, dt, self.angle0, thrust, True, mass)
        self.pos = (y[0], y[1], y[2])
        self.vel = (y[3], y[4], y[5])
        self.t += dt
        if burning:
            stg = self.stages[self.cur]
            self.fuel[self.cur] = max(0.0, self.fuel[self.cur] - self.burn_rate(stg) * self.throttle * dt)
        mp, mv, _ = moon_state(self.t, self.angle0)
        self._contact(EARTH, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        self._contact(MOON, mp, mv)

    def advance(self, real_dt, info):
        self.update_throttle(real_dt)
        self.update_attitude(real_dt, info)

        warp = WARPS[self.warp_idx]
        if self.throttle > 0 and warp > 50:
            warp = 50
        sim_seconds = real_dt * warp
        preferred = 0.15 if self.throttle > 0 else 2.0
        substeps = min(MAX_SUBSTEPS, max(1, math.ceil(sim_seconds / preferred)))
        dt = sim_seconds / substeps

        stg = self.cur_stage()
        thrust = (0.0, 0.0, 0.0)
        burning = False
        if stg and self.throttle > 0 and self.fuel[self.cur] > 0:
            fa = self.throttle * stg["thrust"] / self.ship_mass()
            thrust = vscl(self.fwd, fa)
            burning = True

        for _ in range(substeps):
            self._physics_step(dt, thrust, burning)
            if self.crashed:
                break

    # -- trajectory prediction --------------------------------------------
    def predict(self, info):
        horizon = min(info["period"] * 1.4, 6 * 86400) if info["bound"] else 5 * 86400
        if not math.isfinite(horizon) or horizon < 600:
            horizon = 2 * 3600
        dt = horizon / PRED_STEPS
        mass = self.ship_mass()
        y = (self.pos[0], self.pos[1], self.pos[2],
             self.vel[0], self.vel[1], self.vel[2])
        tt = self.t
        pts = [(y[0], y[1], y[2])]
        hit = None
        for i in range(PRED_STEPS):
            y = rk4(y, tt, dt, self.angle0, (0.0, 0.0, 0.0), True, mass)
            tt += dt
            if i % 2 == 0:
                pts.append((y[0], y[1], y[2]))
            rE = math.sqrt(y[0] * y[0] + y[1] * y[1] + y[2] * y[2])
            if rE < EARTH.radius:
                hit = ("Earth", (y[0], y[1], y[2]))
                break
            mp, _, _ = moon_state(tt, self.angle0)
            if vdist((y[0], y[1], y[2]), mp) < MOON.radius:
                hit = ("Moon", (y[0], y[1], y[2]))
                break
        return pts, hit

    # -- commands ----------------------------------------------------------
    def set_message(self, text, secs=3):
        self.message = text
        self.message_until = self.t  # game sets real wall-clock; kept simple here

    def set_hold(self, mode):
        self.hold = mode
        self.set_message(HOLD_NAMES[mode] + " hold" if mode != "off" else "SAS off", 1.6)

    def do_stage(self):
        if self.cur < len(self.stages):
            self.cur += 1
            nxt = self.cur_stage()
            self.set_message("Staged - " + (nxt["name"] if nxt else "capsule only, no engine"), 2.5)

    def set_warp(self, d):
        self.warp_idx = int(clamp(self.warp_idx + d, 0, len(WARPS) - 1))
        self.set_message("Time warp %dx" % WARPS[self.warp_idx], 1.2)

    # -- scenarios ---------------------------------------------------------
    def load_scenario(self, name):
        self.stages = make_stages()
        self.fuel = [s["fuel_max"] for s in self.stages]
        self.throttle = 0.0
        self.hold = "off"
        self.landed = False
        self.landed_body = ""
        self.crashed = False
        self.t = 0.0
        self.angle0 = 0.0
        self.trail = []
        self.warp_idx = 0
        self.last_scenario = name

        if name == "pad":
            self.pos = (EARTH.radius, 0.0, 0.0)
            self.vel = (0.0, 0.0, 0.0)
            self.fwd = (1.0, 0.0, 0.0)
            self.up = (0.0, 0.0, 1.0)
            self.cur = 0
            self.landed = True
            self.set_message("On the launch pad. Throttle up (Shift), then pitch/yaw to fly a gravity turn.", 7)
        elif name == "leo":
            r = EARTH.radius + 3e5
            vc = math.sqrt(MU_E / r)
            self.pos = (r, 0.0, 0.0)
            self.vel = (0.0, vc, 0.0)
            self.fwd = (0.0, 1.0, 0.0)
            self.up = (1.0, 0.0, 0.0)
            self.cur = 2
            self.fuel[0] = self.fuel[1] = 0.0
            self.set_message("300 km circular orbit. Hold prograde (1) and burn toward the Moon.", 7)
        elif name == "tli":
            r = EARTH.radius + 3e5
            a = (r + MOON_DIST) / 2.0
            vp = math.sqrt(MU_E * (2.0 / r - 1.0 / a))
            self.pos = (-r, 0.0, 0.0)
            self.vel = (0.0, -vp, 0.0)
            self.fwd = (0.0, -1.0, 0.0)
            self.up = (-1.0, 0.0, 0.0)
            self.cur = 2
            self.fuel[0] = self.fuel[1] = 0.0
            t_transfer = math.pi * math.sqrt(a * a * a / MU_E)
            self.angle0 = -MOON_OMEGA * t_transfer
            self.set_message("Coasting toward the Moon. Time-warp (.) then brake retrograde to capture.", 8)
        elif name == "llo":
            self.angle0 = 0.0
            mp, mv, _ = moon_state(0.0, self.angle0)
            rl = MOON.radius + 1e5
            vc = math.sqrt(MU_M / rl)
            # polar lunar orbit (in the x-z plane) to show off true 3D motion
            self.pos = (mp[0] + rl, mp[1], 0.0)
            self.vel = (mv[0], mv[1], vc)
            self.fwd = (0.0, 0.0, 1.0)
            self.up = (1.0, 0.0, 0.0)
            self.cur = 2
            self.fuel[0] = self.fuel[1] = 0.0
            self.set_message("Polar lunar orbit at 100 km - and the Moon orbits Earth beneath you.", 8)
