"""Headless validation of the physics engine. Run: python test_physics.py"""
import math
import physics as P


def propagate(y, t0, angle0, dt, n):
    t = t0
    for _ in range(n):
        y = P.rk4(y, t, dt, angle0, (0.0, 0.0, 0.0), True, 1.0)
        t += dt
    return y, t


def check(name, cond, detail=""):
    print(("  PASS " if cond else "  FAIL ") + name + ("  " + detail if detail else ""))
    return cond


def main():
    ok = True
    sim = P.Sim()

    # 1) Delta-v budget --------------------------------------------------
    print("Delta-v budget:")
    total, rows = sim.total_delta_v()
    for nm, dv, twr in rows:
        print("   %-10s %5.2f km/s  TWR %.2f" % (nm, dv / 1000, twr))
    ok &= check("total dv >= 15 km/s", total / 1000 >= 15.0, "%.2f km/s" % (total / 1000))
    ok &= check("booster TWR > 1.2 (leaves pad)", rows[0][2] > 1.2, "%.2f" % rows[0][2])

    # 2) LEO: equatorial circular orbit is stable & planar ---------------
    print("LEO (equatorial circular):")
    sim.load_scenario("leo")
    info = sim.orbit_info()
    E0, period = info["energy"], info["period"]
    y = (sim.pos[0], sim.pos[1], sim.pos[2], sim.vel[0], sim.vel[1], sim.vel[2])
    dt = 2.0
    n = round(period / dt)
    max_z = 0.0
    yy, tt = y, 0.0
    for _ in range(n):
        yy = P.rk4(yy, tt, dt, sim.angle0, (0.0, 0.0, 0.0), True, 1.0)
        tt += dt
        max_z = max(max_z, abs(yy[2]))
    r1 = math.sqrt(yy[0]**2 + yy[1]**2 + yy[2]**2)
    sp = math.sqrt(yy[3]**2 + yy[4]**2 + yy[5]**2)
    E1 = sp * sp / 2 - P.MU_E / r1
    drift = abs((E1 - E0) / E0) * 100
    closure = math.dist((yy[0], yy[1], yy[2]), sim.pos) / 1000
    print("   period %.1f min,  incl %.2f deg" % (period / 60, math.degrees(info["inc"])))
    ok &= check("circular speed == sqrt(mu/r)", abs(info["v"] - math.sqrt(P.MU_E / info["r"])) < 1e-6)
    ok &= check("period ~ 90.4 min", abs(period / 60 - 90.4) < 0.5, "%.1f min" % (period / 60))
    ok &= check("inclination ~ 0 deg", math.degrees(info["inc"]) < 1e-6)
    ok &= check("energy drift < 1e-5 %", drift < 1e-5, "%.2e %%" % drift)
    ok &= check("stays planar (max |z| < 1 m)", max_z < 1.0, "%.3f m" % max_z)
    ok &= check("orbit closes < 10 km", closure < 10, "%.2f km" % closure)

    # 3) LLO: polar orbit around the Moon --------------------------------
    print("LLO (polar lunar orbit):")
    sim.load_scenario("llo")
    info = sim.orbit_info()
    ok &= check("reference body is Moon", info["body_name"] == "Moon")
    ok &= check("inclination ~ 90 deg", abs(math.degrees(info["inc"]) - 90) < 0.5,
                "%.1f deg" % math.degrees(info["inc"]))
    ok &= check("nearly circular at 100 km", info["e"] < 0.01 and abs(info["peri_alt"] / 1000 - 100) < 1,
                "e=%.4f peri=%.0f km" % (info["e"], info["peri_alt"] / 1000))
    ok &= check("bound orbit", info["bound"])

    # 4) Trans-lunar coast reaches the Moon (three-body) -----------------
    print("Trans-lunar coast (three-body encounter):")
    sim.load_scenario("tli")
    y = (sim.pos[0], sim.pos[1], sim.pos[2], sim.vel[0], sim.vel[1], sim.vel[2])
    dt = 10.0
    n = round(6 * 86400 / dt)
    tt = 0.0
    min_moon = math.inf
    entered_soi = False
    soi_t = 0.0
    for _ in range(n):
        y = P.rk4(y, tt, dt, sim.angle0, (0.0, 0.0, 0.0), True, 1.0)
        tt += dt
        mp, _, _ = P.moon_state(tt, sim.angle0)
        d = math.dist((y[0], y[1], y[2]), mp)
        if d < min_moon:
            min_moon = d
        if not entered_soi and d < P.MOON_SOI:
            entered_soi = True
            soi_t = tt
    print("   closest approach %.0f km from Moon surface,  SOI entry at %.1f h"
          % ((min_moon - P.MOON.radius) / 1000, soi_t / 3600))
    ok &= check("enters lunar sphere of influence", entered_soi)
    ok &= check("closest approach within 20,000 km of surface",
                (min_moon - P.MOON.radius) / 1000 < 20000)

    print("\n" + ("ALL PHYSICS CHECKS PASSED" if ok else "*** SOME CHECKS FAILED ***"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
