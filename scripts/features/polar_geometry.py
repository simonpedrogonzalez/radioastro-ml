"""Shared polar geometry for docs/radii_ablation_plan.md and docs/radial_fourier_plan.md (§2 of both).

Offsets (dx, dy) in native pixels from a centre map linearly (FITS tangent-plane matrix, as convolve_model) to
offsets X along the restoring-beam major axis and Y along the minor axis (arcsec), as in
clean_recovery_noise_sweep.geometry. A geometry divides X, Y by per-axis scales (sx, sy):
  beam: (a, b) full FWHM axes -> rho = hypot(X/a, Y/b), theta = atan2(Y/b, X/a)   (rho = 1 at one FWHM)
  circ: (sqrt(ab), sqrt(ab))   -> equal-area circular radius, theta = atan2(Y, X)
r_full = largest transformed radius whose whole disk/ellipse, plus the bilinear-interpolation footprint (sqrt(2)
pixels), lies inside valid support and inside the image. Geometries are cached (bounded) per frame and support.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
from astropy.wcs import WCS

GEOMETRIES = ("beam", "circ")
_CACHE: dict = {}
CACHE_SIZE = 4            # two source geometries x (image, PSF) frames


def beam_of(header):
    return float(header["BMAJ"]) * 3600, float(header["BMIN"]) * 3600, float(header["BPA"])


def sky_centre(header, ra_rad, dec_rad):
    """0-based pixel (x, y) of the catalogue position (frame as clean_recovery_noise_sweep.geometry)."""
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    x, y = WCS(header).celestial.world_to_pixel(SkyCoord(ra_rad * u.rad, dec_rad * u.rad, frame="fk5", equinox="J2000"))
    return float(x), float(y)


def ref_centre(header):
    """0-based pixel of the header's reference pixel (the PSF centre)."""
    return float(header["CRPIX1"]) - 1, float(header["CRPIX2"]) - 1


def _make(header, shape, centre, beam, valid, geometry):
    a, b, pa = beam
    M = WCS(header).celestial.pixel_scale_matrix * 3600                   # (dx, dy) -> (east, north) arcsec
    pa = math.radians(pa)
    rot = np.array([[math.sin(pa), math.cos(pa)], [math.cos(pa), -math.sin(pa)]])   # (east, north) -> (X, Y)
    sx, sy = (a, b) if geometry == "beam" else (math.sqrt(a * b),) * 2
    S = np.diag([1 / sx, 1 / sy]) @ rot @ M                               # (dx, dy) -> transformed (u, v)
    Sinv = np.linalg.inv(S)
    sing = np.linalg.svd(Sinv, compute_uv=False)                          # pixels per transformed unit
    yy, xx = np.indices(shape, dtype=float)
    dx, dy = xx - centre[0], yy - centre[1]
    u, v = S[0, 0] * dx + S[0, 1] * dy, S[1, 0] * dx + S[1, 1] * dy
    r, theta = np.hypot(u, v), np.arctan2(v, u)
    # Pixels outside the image count as invalid: pad by one ring of invalid pixels.
    py, px = np.indices((shape[0] + 2, shape[1] + 2), dtype=float) - 1
    pad = np.zeros((shape[0] + 2, shape[1] + 2), bool)
    pad[1:-1, 1:-1] = valid
    pdx, pdy = px - centre[0], py - centre[1]
    r_pad = np.hypot(S[0, 0] * pdx + S[0, 1] * pdy, S[1, 0] * pdx + S[1, 1] * pdy)
    r_edge = float(r_pad[~pad].min())
    pix = math.sqrt(abs(np.linalg.det(M)))
    return dict(geometry=geometry, r=r, theta=np.mod(theta, 2 * np.pi), valid=valid, centre=centre, S=S, Sinv=Sinv,
                smax=float(sing[0]), smin=float(sing[-1]), r_full=r_edge - math.sqrt(2) / float(sing[-1]),
                wmax=max(a / sx, b / sy), pix=pix, beam_px=math.pi * a * b / (4 * math.log(2)) / pix ** 2)


def geometry(header, shape, centre, valid, geometry_name, beam=None):
    """Cached geometry dict (r, theta, r_full, maps) for a frame; beam defaults to the header's restoring beam."""
    beam = beam or beam_of(header)
    cards = tuple(str(header.get(k)) for k in ("CTYPE1", "CTYPE2", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2", "CDELT1",
                                                 "CDELT2", "PC1_1", "PC1_2", "PC2_1", "PC2_2", "CD1_1", "CD1_2",
                                                 "CD2_1", "CD2_2", "RADESYS", "EQUINOX", "LONPOLE", "LATPOLE"))
    key = (cards, tuple(shape), tuple(centre), tuple(beam), geometry_name,
           hashlib.sha1(np.ascontiguousarray(valid, bool).tobytes()).hexdigest())
    if key not in _CACHE:
        if len(_CACHE) >= CACHE_SIZE:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = _make(header, tuple(shape), tuple(centre), tuple(beam), np.asarray(valid, bool), geometry_name)
    return _CACHE[key]


def case_geometries(planes, centre_radec, reference_beam, rho_tol=1e-4):
    """{"beam"|"circ": image geometry, "psf.beam"|"psf.circ": PSF geometry} for one case. Checks that the case
    beam equals the reference beam and that the beam geometry (linear tangent plane at the catalogue position)
    reproduces the stored reference rho (spherical offsets) to rho_tol relative."""
    header, omega = planes["header"], planes["omega"]
    beam = beam_of(header)
    if not np.allclose(beam, [reference_beam[k] for k in ("major_arcsec", "minor_arcsec", "position_angle_deg")],
                       rtol=1e-6, atol=1e-6):
        raise ValueError(f"Case beam {beam} differs from the reference beam {reference_beam}")
    centre = sky_centre(header, *centre_radec)
    out = {g: geometry(header, omega.shape, centre, omega, g, beam) for g in GEOMETRIES}
    err = float(np.max(np.abs(out["beam"]["r"] - planes["rho"]) / (1 + planes["rho"])))
    if err > rho_tol:
        raise ValueError(f"Beam geometry does not reproduce the stored rho (max |diff| {err:.3g})")
    if "psf" in planes:
        psf_valid = np.isfinite(planes["psf"])
        pc = ref_centre(planes["psf_header"])
        out.update({f"psf.{g}": geometry(planes["psf_header"], psf_valid.shape, pc, psf_valid, g, beam)
                    for g in GEOMETRIES})
    return out
