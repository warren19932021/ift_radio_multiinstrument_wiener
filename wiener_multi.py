"""IFT-style Wiener filtering for a multi-instrument radio toy model.

This module implements the *free Gaussian theory* of Information Field Theory
for a simple two-instrument setting:

- a single dish (Effelsberg-like) with beam B_sd
- an interferometer (MERLIN-like) with dirty beam B_if

The signal field s is defined on a 2D grid, with an isotropic Gaussian prior
covariance S(k) in Fourier space.  Each instrument i has a linear response
R_i and white Gaussian noise with covariance N_i = σ_i² I.

For this setting the Wiener posterior is

    P(s|d) = G(s - m, D),   m = D j,

with

    j = Σ_i R_i^† N_i^{-1} d_i,
    D^{-1} = S^{-1} + Σ_i R_i^† N_i^{-1} R_i.

Here we work in Fourier space, where convolutions by B_sd and B_if become
simple multiplications.
"""

import numpy as np


def prior_power_spectrum(kx, ky, k0=3.0):
    """Isotropic prior power spectrum S(k) with mild high-k suppression.

    We use a rational form

        S(k) = 1 / (1 + (k / k0)^2),

    which prefers smooth fields on large scales (small k) but does not
    exponentially kill small-scale information. This makes it easier for
    the interferometer data to dominate at high spatial frequencies.

    Parameters
    ----------
    kx, ky : 2D arrays
        Fourier-grid coordinates.
    k0 : float
        Scale in Fourier space that controls the correlation length.

    Returns
    -------
    S : 2D array
        Prior power spectrum S(k).
    """
    k = np.sqrt(kx**2 + ky**2)
    S = 1.0 / (1.0 + (k / k0) ** 2)
    S += 1e-6  # avoid zeros
    return S


def wiener_maps_multi_instrument(sky, dirty_sd, dirty_if, psf_sd, psf_if, kx, ky,
                                 sigma_sd, sigma_if):
    """Compute single-dish, interferometer-only and joint Wiener maps.

    This implements the multi-instrument Wiener filter

        m_i   = D_i j_i,       D_i^{-1} = S^{-1} + R_i^† N_i^{-1} R_i
        m     = D j,           D^{-1}   = S^{-1} + Σ_i R_i^† N_i^{-1} R_i
        j     = Σ_i R_i^† N_i^{-1} d_i,

    for i = {single_dish, interferometer}, assuming white noise
    N_i = σ_i² I and a diagonal prior covariance in Fourier space S(k).

    Parameters
    ----------
    sky : 2D array
        True sky (only used for reference / plotting).
    dirty_sd, dirty_if : 2D arrays
        Noisy data for single dish and interferometer.
    psf_sd, psf_if : 2D arrays
        PSFs / dirty beams of the two instruments.
    kx, ky : 2D arrays
        Fourier-grid coordinates.
    sigma_sd, sigma_if : float
        Noise standard deviations (σ_sd, σ_if).

    Returns
    -------
    maps : dict
        Real-space Wiener maps: "true", "single_sd", "single_if", "joint".
    kspace : dict
        Fourier-space quantities: prior S(k), Wiener mean m_joint(k),
        Wiener variance D_joint(k), and the filter factors.
    """
    # Fourier representation of the responses R_i via their PSFs
    B_sd_k = np.fft.fft2(np.fft.ifftshift(psf_sd))
    B_if_k = np.fft.fft2(np.fft.ifftshift(psf_if))

    # Optional: up-weight interferometer contribution to highlight small-scale information.
    w_if = 1.0
    B_if_k *= w_if

    S_k = prior_power_spectrum(kx, ky)

    # Noise covariances (white): N_i = σ_i² I → N_i^{-1} = 1/σ_i²
    N_sd_inv = 1.0 / (sigma_sd**2)
    N_if_inv = 1.0 / (sigma_if**2)

    # Data in Fourier space
    d_sd_k = np.fft.fft2(dirty_sd)
    d_if_k = np.fft.fft2(dirty_if)

    # Instrument-wise contributions R_i^† N_i^{-1} d_i and R_i^† N_i^{-1} R_i
    j_k = (np.conj(B_sd_k) * N_sd_inv * d_sd_k +
           np.conj(B_if_k) * N_if_inv * d_if_k)

    D_inv_k = (1.0 / S_k +
               np.abs(B_sd_k)**2 * N_sd_inv +
               np.abs(B_if_k)**2 * N_if_inv)

    D_k = 1.0 / D_inv_k
    m_joint_k = D_k * j_k

    # Single-instrument Wiener filters for comparison
    D_sd_inv_k = 1.0 / S_k + np.abs(B_sd_k)**2 * N_sd_inv
    D_if_inv_k = 1.0 / S_k + np.abs(B_if_k)**2 * N_if_inv

    D_sd_k = 1.0 / D_sd_inv_k
    D_if_k = 1.0 / D_if_inv_k

    j_sd_k = np.conj(B_sd_k) * N_sd_inv * d_sd_k
    j_if_k = np.conj(B_if_k) * N_if_inv * d_if_k

    m_sd_k = D_sd_k * j_sd_k
    m_if_k = D_if_k * j_if_k

    # Back to real space
    m_joint = np.fft.ifft2(m_joint_k).real
    m_sd = np.fft.ifft2(m_sd_k).real
    m_if = np.fft.ifft2(m_if_k).real

    maps = {
        "true": sky,
        "single_sd": m_sd,
        "single_if": m_if,
        "joint": m_joint,
    }

    kspace = {
        "S_k": S_k,
        "D_joint_k": D_k,
        "m_joint_k": m_joint_k,
        "B_sd_k": B_sd_k,
        "B_if_k": B_if_k,
    }

    return maps, kspace


def sample_posterior_joint(kspace, n_samples=32, seed=0):
    """Draw samples from the joint Gaussian posterior.

    For the free theory the posterior is Gaussian,

        P(s|d) = G(s - m, D),

    with mean m(k) and covariance D(k) in Fourier space. This function draws
    complex Gaussian noise in k-space with variance D(k) and transforms it
    back to produce real-space samples.

    Parameters
    ----------
    kspace : dict
        Output of :func:`wiener_maps_multi_instrument`, must contain
        "m_joint_k" and "D_joint_k".
    n_samples : int
        Number of Monte-Carlo samples.
    seed : int
        RNG seed for reproducibility.

    Returns
    -------
    samples : ndarray, shape (n_samples, nx, ny)
        Realizations drawn from the posterior 𝒢(m, D).
    """
    rng = np.random.default_rng(seed)
    m_joint_k = kspace["m_joint_k"]
    D_joint_k = kspace["D_joint_k"]

    samples = []
    for _ in range(n_samples):
        eta_real = rng.standard_normal(m_joint_k.shape)
        eta_imag = rng.standard_normal(m_joint_k.shape)
        eta = (eta_real + 1j * eta_imag) / np.sqrt(2.0)
        s_k = m_joint_k + np.sqrt(D_joint_k) * eta
        s = np.fft.ifft2(s_k).real
        samples.append(s)

    return np.stack(samples, axis=0)
