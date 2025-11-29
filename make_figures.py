import os
import numpy as np
import matplotlib.pyplot as plt

from model import (
    create_grid,
    make_true_sky,
    make_single_dish_psf,
    make_interferometer_clean_beam,
    make_merlin_like_uv_and_dirty_beam,
    simulate_data,
)
from wiener_multi import wiener_maps_multi_instrument, sample_posterior_joint


# ----------------------------------------------------------------------
# Plotting helpers (integrated here for a compact 3-file demo)
# ----------------------------------------------------------------------


def plot_uv_tracks(tracks, filename):
    fig, ax = plt.subplots(figsize=(6, 4))
    for u_vals, v_vals in tracks:
        ax.plot(u_vals, v_vals)
    ax.set_xlabel("u (wavelengths)")
    ax.set_ylabel("v (wavelengths)")
    ax.set_title("u-v tracks (MERLIN-like, dec = 40°)")
    ax.axhline(0.0, linewidth=0.5)
    ax.axvline(0.0, linewidth=0.5)
    ax.grid(True, linewidth=0.5, linestyle=":")
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def plot_psfs(psf_sd, psf_if, filename):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Single-dish PSF
    im0 = axes[0].imshow(psf_sd, origin="lower")
    axes[0].set_title("Single dish PSF")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Interferometer restoring beam
    im1 = axes[1].imshow(psf_if, origin="lower")
    axes[1].set_title("Interferometer restoring beam")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    # Put the common title slightly below the top edge and keep room for it
    fig.suptitle("Point-spread functions", y=0.98)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])

    fig.savefig(filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_wiener_maps(maps, filename):
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    order = [
        ("true", "True sky $s$"),
        ("single_sd", "Single-dish map $m_{\\mathrm{SD}}$"),
        ("single_if", "Interferometer map $m_{\\mathrm{IF}}$"),
        ("joint", "Joint map $m_{\\mathrm{joint}}$"),
    ]
    for ax, (key, title) in zip(axes.flat, order):
        im = ax.imshow(maps[key], origin="lower")
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Multi-instrument Wiener reconstructions", y=0.98)
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def plot_uncertainty(m_joint, m_single_sd, var_map, filename):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    # Left: difference between joint and single-dish maps highlights
    # the additional small-scale structure contributed by the interferometer.
    delta = m_joint - m_single_sd
    im0 = axes[0].imshow(delta, origin="lower")
    axes[0].set_title("Joint - single-dish (added detail)")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Right: posterior uncertainty (r.m.s.) from Monte-Carlo samples.
    im1 = axes[1].imshow(np.sqrt(var_map), origin="lower")
    axes[1].set_title("Approx. uncertainty (r.m.s.)")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    fig.suptitle("Multi-instrument gain and uncertainty", y=0.98)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def main():
    # 1. Grid and sky
    l, m, kx, ky = create_grid()
    sky = make_true_sky(l, m)

    # 2. Instrument PSFs and u-v tracks
    psf_sd = make_single_dish_psf(l, m)
    # MERLIN-like u-v coverage and corresponding dirty beam (for illustration)
    uv_mask, dirty_beam, tracks = make_merlin_like_uv_and_dirty_beam(n_pix=sky.shape[0])
    # Effective interferometer PSF after deconvolution (CLEAN restoring beam)
    psf_if = make_interferometer_clean_beam(l, m)

    # 3. Simulated data: single dish noisy & low-res, interferometer clean & hi-res
    dirty_sd, dirty_if, noise_info = simulate_data(
        sky,
        psf_sd,
        psf_if,
        noise_sd=0.07,   # single dish: noisy, only large scales are reliable
        noise_if=0.02,   # interferometer: cleaner, provides small-scale detail
        seed=0,
    )

    # 4. Multi-instrument Wiener reconstructions
    maps, kspace = wiener_maps_multi_instrument(
        sky,
        dirty_sd,
        dirty_if,
        psf_sd,
        psf_if,
        kx,
        ky,
        noise_info["sigma_sd"],
        noise_info["sigma_if"],
    )

    # 5. Posterior samples and uncertainty map
    samples = sample_posterior_joint(kspace, n_samples=48, seed=1)
    var_map = np.var(samples, axis=0)

    # 6. Figures
    out_dir = "figures"
    os.makedirs(out_dir, exist_ok=True)
    plot_uv_tracks(tracks, os.path.join(out_dir, "fig1_uv_tracks.png"))
    plot_psfs(psf_sd, psf_if, os.path.join(out_dir, "fig2_psfs.png"))
    plot_wiener_maps(maps, os.path.join(out_dir, "fig3_wiener_maps.png"))
    plot_uncertainty(maps["joint"], maps["single_sd"], var_map,
                    os.path.join(out_dir, "fig4_uncertainty.png"))
    print("Figures written to:", os.path.abspath(out_dir))


if __name__ == "__main__":
    main()
