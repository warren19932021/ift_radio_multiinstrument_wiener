# IFT radio multi-instrument Wiener demo

Toy example of **Information Field Theory (IFT)** for **multi-instrument radio
imaging**, combining a single-dish telescope and a radio interferometer in one
Bayesian framework.

The code illustrates:

- Gaussian random-field prior on the sky with power spectrum $S(k)$,
- linear instrument responses for single dish and interferometer,
- multi-instrument Wiener filter in Fourier space,
- posterior sampling and r.m.s. uncertainty maps.

---

## Conceptual model

Sky brightness field $s(\mathbf{x})$ on a 2D grid:

- Prior (IFT style):  
  $s \sim \mathcal{G}(0, S)$ with  
  $S(k) = 1 / [1 + (k/k_0)^2]$.

- Single-dish data:  
  $d_\mathrm{SD} = R_\mathrm{SD} s + n_\mathrm{SD}$,  
  broad Gaussian PSF, noise variance $\sigma_\mathrm{SD}^2$.

- Interferometer data:  
  $d_\mathrm{IF} = R_\mathrm{IF} s + n_\mathrm{IF}$,  
  narrow Gaussian “restoring beam”, noise variance $\sigma_\mathrm{IF}^2$.

Stacked system:

$$
P(s|d) = \mathcal{G}(s; m_\mathrm{joint}, D), \quad
D = (S^{-1} + R^\dagger N^{-1} R)^{-1}, \quad
m_\mathrm{joint} = D R^\dagger N^{-1} d .
$$

Posterior samples $s^{(i)}$ are drawn from
$\mathcal{G}(m_\mathrm{joint}, D)$ and used to estimate the r.m.s.
uncertainty map.

---

## Files

- `make_all_figures.py` – main script, generates all figures.
- `instruments.py` – definitions of PSFs and response operators.
- `wiener_reconstruction.py` – Wiener filtering and posterior sampling.
- `figures/` – output directory for PNG figures.

---

## Usage

Dependencies: `numpy`, `scipy`, `matplotlib`.

```bash
python make_all_figures.py
```

The script creates:

1. `fig1_uv_tracks.png` – schematic u–v tracks (MERLIN-like).
2. `fig2_psfs.png` – single-dish PSF and interferometer restoring beam.
3. `fig3_wiener_maps.png` – true sky, single-dish map, interferometer map,
   joint multi-instrument map.
4. `fig4_uncertainty.png` – joint–minus–single-dish “gain” map and
   posterior r.m.s. uncertainty.

These figures demonstrate how large-scale structure is constrained mainly by
the single dish, while small-scale structure is sharpened by the
interferometer, all within a single Gaussian IFT posterior.
