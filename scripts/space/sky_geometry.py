#!/usr/bin/env python3
"""Sun and sky-body directions for the Moon and Europa sites (worlds.ts SPECS sun / sky.dir).

python3 scripts/space/sky_geometry.py

Site frame (worlds.ts): +x east, +y up, +z south. Both bodies are tidally locked, so the parent planet (Earth / Jupiter)
stands near the sub-planet point (lat 0, lon 0) of the body and does not move across the sky; only libration (Moon,
+-7-8 deg) moves it, which is ignored here. The Sun is placed by its sub-solar longitude (local time); its latitude is
taken as 0 (lunar spin-axis tilt 1.54 deg, Europa ~0.1 deg plus Jupiter's 3.1 deg obliquity: ignored).

Phase angle of the planet seen from the site ~= 180 deg - (Sun-planet elongation), because the planet is much nearer
than the Sun; lit fraction = (1 + cos phase) / 2.
"""
import math

def local(lat, lon, d):
    """Body-fixed unit vector d (x to lon 0, z to north pole) -> site (east, up, south)."""
    la, lo = math.radians(lat), math.radians(lon)
    up = (math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la))
    east = (-math.sin(lo), math.cos(lo), 0.0)
    north = (-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la))
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))  # noqa: E731
    return (dot(d, east), dot(d, up), -dot(d, north))

def site(name, lat, lon, sub_solar_lon, planet, planet_radius_km, distance_km):
    sun = local(lat, lon, (math.cos(math.radians(sub_solar_lon)), math.sin(math.radians(sub_solar_lon)), 0.0))
    body = local(lat, lon, (1.0, 0.0, 0.0))
    elong = math.degrees(math.acos(sum(a * b for a, b in zip(sun, body))))
    phase = 180.0 - elong
    diam = 2 * math.degrees(math.atan(planet_radius_km / distance_km))
    el = lambda v: math.degrees(math.asin(v[1]))  # noqa: E731
    print(f"{name}: site {lat:.2f} N {lon:.2f} E, sub-solar lon {sub_solar_lon:.2f}")
    print(f"  sun   dir [{sun[0]:.4f}, {sun[1]:.4f}, {sun[2]:.4f}]  elevation {el(sun):.1f} deg (east: morning)")
    print(f"  {planet:7s} dir [{body[0]:.4f}, {body[1]:.4f}, {body[2]:.4f}]  elevation {el(body):.1f} deg (west)")
    print(f"  {planet} angular diameter {diam:.2f} deg, phase angle {phase:.1f} deg, lit fraction {(1 + math.cos(math.radians(phase))) / 2:.2f}")

if __name__ == "__main__":
    # Mare Undarum (IAU feature centre 7.5 N 68.7 E); Earth mean radius 6371 km, mean distance 384 400 km (NASA fact sheets)
    site("Moon / Mare Undarum", 7.0, 68.95, 134.75, "Earth", 6371.0, 384400.0)
    # Europa: a ridged-plains site on the trailing hemisphere (75 E; the trailing apex is 90 E); Jupiter equatorial radius 71 492 km, orbit 670 900 km
    site("Europa / ridged plains", 8.0, 75.13, 134.83, "Jupiter", 71492.0, 670900.0)
