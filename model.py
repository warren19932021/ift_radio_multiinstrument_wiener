import numpy as np

"""Model and data simulation for the multi-instrument IFT toy.

This module defines

- the *signal domain* (a 2D image grid),
- a simple "true sky" s(l, m) with diffuse and compact emission,
- two instrument responses:
    - a single dish (Effelsberg-like) with a Gaussian beam B_sd,
    - a MERLIN-like interferometer with u–v tracks and a dirty beam B_if,
- simulated noisy data d_sd, d_if.

In IFT notation these pieces are

    s        ↔  sky
    d_i      ↔  dirty_sd, dirty_if
    R_i      ↔  convolution with psf_sd / psf_if
    N_i      ↔  σ_i² I  (white noise for each instrument)

The actual Wiener inference is implemented in :mod:`wiener_multi`.
"""

def create_grid(n_pix=64, fov_rad=0.12):
    """Create image and Fourier grids.

    Returns l, m image-plane coordinates and kx, ky Fourier coordinates.
    """
    extent = fov_rad / 2.0
    l_1d = np.linspace(-extent, extent, n_pix, endpoint=False)
    m_1d = np.linspace(-extent, extent, n_pix, endpoint=False)
    l, m = np.meshgrid(l_1d, m_1d, indexing="xy")  # image grid

    # Fourier grid (up to 2π factors)
    dk = 1.0 / (l_1d[1] - l_1d[0]) / n_pix
    k_1d = dk * np.fft.fftfreq(n_pix) * n_pix
    kx, ky = np.meshgrid(k_1d, k_1d, indexing="xy")
    return l, m, kx, ky


def make_true_sky(l, m):
    """Three Gaussian blobs as a toy 'true sky'."""
    blobs = [
        dict(amp=1.0, l0=-0.02, m0=0.03, sigma=0.01),
        dict(amp=0.8, l0=0.03,  m0=0.03, sigma=0.01),
        dict(amp=0.9, l0=0.01,  m0=-0.02, sigma=0.008),
    ]
    sky = np.zeros_like(l)
    for b in blobs:
        r2 = (l - b["l0"])**2 + (m - b["m0"])**2
        sky += b["amp"] * np.exp(-0.5 * r2 / b["sigma"]**2)
    return sky


def make_single_dish_psf(l, m, fwhm_rad=0.06):
    """Simple Gaussian single-dish PSF."""
    sigma = fwhm_rad / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    r2 = l**2 + m**2
    psf = np.exp(-0.5 * r2 / sigma**2)
    psf /= psf.sum()
    return psf


def make_interferometer_clean_beam(l, m, fwhm_rad=0.02):
    """Narrow Gaussian 'restoring beam' for the interferometer.

    This represents the effective high-resolution response after
    deconvolution (e.g. CLEAN + restoring beam), in contrast to the
    dirty beam derived directly from the u-v mask.
    """
    sigma = fwhm_rad / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    r2 = l**2 + m**2
    psf = np.exp(-0.5 * r2 / sigma**2)
    psf /= psf.sum()
    return psf


def make_merlin_like_uv_and_dirty_beam(n_pix=64, dec_deg=40.0):
    """MERLIN-like u–v sampling mask and corresponding dirty beam.

    Returns uv_mask, dirty_beam, tracks.
    """
    dec_rad = np.deg2rad(dec_deg)
    uv_mask = np.zeros((n_pix, n_pix), dtype=float)
    center = (n_pix // 2, n_pix // 2)

    radii = [6, 12, 20, 28]  # pixel units
    theta_max = np.deg2rad(120.0)  # arcs instead of full circles
    n_theta = 800
    thetas = np.linspace(-theta_max, theta_max, n_theta)

    tracks = []

    for r in radii:
        u_vals = r * np.cos(thetas)
        v_vals = r * np.sin(thetas) * np.sin(dec_rad)

        i = np.round(center[1] + v_vals).astype(int)
        j = np.round(center[0] + u_vals).astype(int)

        valid = (i >= 0) & (i < n_pix) & (j >= 0) & (j < n_pix)
        i = i[valid]
        j = j[valid]

        uv_mask[i, j] = 1.0
        tracks.append((u_vals[valid], v_vals[valid]))

    # add symmetric points (-u, -v)
    uv_mask = np.maximum(uv_mask, np.flipud(np.fliplr(uv_mask)))

    dirty_beam = np.fft.ifft2(uv_mask)
    dirty_beam = np.fft.fftshift(np.real(dirty_beam))
    dirty_beam /= np.max(np.abs(dirty_beam))
    return uv_mask, dirty_beam, tracks


def simulate_data(sky, psf_sd, psf_if, noise_sd=0.02, noise_if=0.02, seed=42):
    """Simulate noisy dirty images for both instruments."""
    rng = np.random.default_rng(seed)

    def convolve(psf, img):
        psf_k = np.fft.fft2(np.fft.ifftshift(psf))
        img_k = np.fft.fft2(img)
        return np.fft.ifft2(psf_k * img_k).real

    dirty_sd = convolve(psf_sd, sky)
    dirty_if = convolve(psf_if, sky)

    dirty_sd_noisy = dirty_sd + noise_sd * rng.standard_normal(sky.shape)
    dirty_if_noisy = dirty_if + noise_if * rng.standard_normal(sky.shape)

    return dirty_sd_noisy, dirty_if_noisy, dict(sigma_sd=noise_sd, sigma_if=noise_if)
