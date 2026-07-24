# Geometric + Transport Tortuosity from SEM Images

Python tool that computes **both geometric and transport tortuosity** of the pore network visible in a 2-D SEM (or optical) micrograph.

The pre-processing pipeline deliberately follows the same OpenCV-based computer-vision style used in:

- [grain-watershed](https://github.com/mehDN/grain-watershed) repository  
- Mehdi Nourazar, *Computational Materials Science* **262**, 114388 (2026)  
  DOI: [10.1016/j.commatsci.2025.114388](https://doi.org/10.1016/j.commatsci.2025.114388)  
- Mehdi Nourazar & Pavel A. Korzhavyi, *Physical Review Materials* **9**, 103404 (2025)  
  DOI: [10.1103/35tp-fss7](https://doi.org/10.1103/35tp-fss7)

Main script: `tort_geotrans.py`

---

## 1. Scientific Definitions

### Geometric tortuosity

\[
\tau_{\rm geo} = \frac{\langle L_{\rm geodesic}\rangle}{L_{\rm Euclidean}}
\]

Average length of the shortest continuous path that stays inside the pore phase, divided by the straight-line distance between opposite boundaries of the image.

### Transport (diffusive) tortuosity

\[
\tau_{\rm trans} = \frac{\varepsilon}{D_{\rm eff}}
\]

(with bulk diffusivity \(D_0 = 1\)).  
\(D_{\rm eff}\) is obtained by solving the steady-state diffusion (Laplace) equation on the pore voxels with a finite-difference method.  
This is **exactly the same definition** used by PoreSpy’s `tortuosity_fd`.

In almost all porous materials one observes:

\[
\tau_{\rm trans} \;\ge\; \tau_{\rm geo}
\]

because transport tortuosity also accounts for constrictions and flux-weighted path distributions.

---

## 2. Algorithm Overview

| Step | Operation | Notes |
|------|-----------|-------|
| 1 | Load image (gray / BGR / BGRA) | – |
| 2 | Convert to grayscale | – |
| 3 | Gaussian blur (5×5) | Same noise-reduction step as the Canny pipelines in the Nourazar papers |
| 4 | Otsu (or adaptive) thresholding | Identical flag combination to `grains_watershed.py` |
| 5 | Morphological opening + closing + hole filling + small-object removal | Direct analogue of the cleaning steps before watershed |
| 6 | **Geometric tortuosity** – multi-start geodesic search (`skimage.graph.route_through_array`) | – |
| 7 | **Transport tortuosity** – sparse finite-difference solution of \(\nabla\cdot(\nabla c)=0\) | Dirichlet BCs on opposite faces; only percolating component retained |
| 8 | Annotated visualisation + concentration field | Gold pore outlines / path / \(\tau\) labels; colour-mapped concentration field image written to results |

The code automatically tests both threshold polarities and retains the one that yields continuous (percolating) pathways.

---

## 3. Annotated visualisation

For each evaluated direction the script writes `tortuosity_annotated_v.png` / `tortuosity_annotated_h.png`. The raw SEM microstructure remains fully visible; only annotation layers are drawn on top, all in **RGB `(252, 191, 73)`** (OpenCV BGR `(73, 191, 252)`, constant `ANNOT_COLOR_BGR`):

| Layer | Description | Colour |
|-------|-------------|--------|
| Pore outlines | Contours of the cleaned pore mask (`cv2.findContours` + `drawContours`) — a line around every pore region, not a filled overlay | RGB `(252, 191, 73)` |
| Geodesic path | One example shortest path through the continuous pore phase (when a path exists) | RGB `(252, 191, 73)` |
| Numeric labels | Direction, porosity \(\varepsilon\), \(\tau_{\rm geo}\), \(\tau_{\rm trans}\) | RGB `(252, 191, 73)` |

This matches the annotation style used by the geometric-only companion script `tort.py`.

A binary pore mask and a concentration-field image from the diffusion solve are written separately.

---

## 4. Installation

```bash
pip install opencv-python-headless scikit-image scipy numpy
```

No OpenPNM / PoreSpy dependency is required; the transport solver is a pure SciPy sparse finite-difference implementation.

---

## 5. Usage

```bash
python tort_geotrans.py -i <SEM_image.png> [options]
```

### Required argument

| Argument | Description |
|----------|-------------|
| `-i`, `--image` | Path to the input SEM / microstructure image |

### Optional arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `-o`, `--output_dir` | `.` | Directory where results are written |
| `--direction` | `both` | `vertical`, `horizontal`, or `both` |
| `--min_pore_area` | `15` | Minimum connected pore area (pixels) to keep |
| `--invert` | off | Force inverted threshold polarity |
| `--adaptive` | off | Use adaptive thresholding (useful for uneven illumination) |
| `--n_paths` | `30` | Number of random start points for geometric tortuosity |
| `--seed` | `42` | Random seed for reproducibility |
| `--auto_polarity` | on | Automatically try both polarities and keep the better one |

### Typical commands

```bash
# Analyse both directions on the supplied example image
python tort_geotrans.py -i sem.png --direction both --n_paths 25

# Only horizontal direction, forced polarity
python tort_geotrans.py -i my_foam.png --direction horizontal --invert

# Adaptive threshold for images with strong brightness gradients
python tort_geotrans.py -i uneven_sem.png --adaptive --n_paths 40

# Write outputs into a folder
python tort_geotrans.py -i sem.png -o results/
```

---

## 6. Example run on `sem.png`

```text
====================================================================
Geometric + Transport Tortuosity Analysis
OpenCV pre-processing  |  geodesic paths  |  finite-difference diffusion
====================================================================
Image                : sem.png
Size (W × H)         : 282 × 196 px
Directions           : both

--- VERTICAL ---
  Polarity            : normal
  Porosity (geo)      : 47.02 %
  Effective porosity  : 38.63 %
  Geometric τ         : FAILED
  Transport τ         : 7.5410

--- HORIZONTAL ---
  Polarity            : normal
  Porosity (geo)      : 47.02 %
  Effective porosity  : 38.63 %
  Geometric τ         : 1.3341
  Transport τ         : 3.8950
  Geo. paths used     : 16
====================================================================
```

### Interpretation

- **Horizontal** pathways are relatively open (\(\tau_{\rm geo}\approx 1.33\), \(\tau_{\rm trans}\approx 3.90\)).
- **Vertical** pathways are highly constricted; the pure geometric method finds no continuous shortest path, while the transport method still detects a weakly percolating network with a high tortuosity factor (\(\tau_{\rm trans}\approx 7.5\)).

---

## 7. Output files

| File | Content |
|------|---------|
| `pore_mask_v.png` / `pore_mask_h.png` | Binary pore mask (255 = pore, 0 = solid) |
| `tortuosity_annotated_v.png` / `tortuosity_annotated_h.png` | Original image with gold pore outlines, geodesic path, and \(\tau_{\rm geo}\) / \(\tau_{\rm trans}\) / \(\varepsilon\) labels |
| `concentration_v.png` / `concentration_h.png` | Colour-mapped steady-state concentration field on the pore phase (turbo colormap; solid = original SEM; gold labels) |
| `concentration_raw_v.png` / `concentration_raw_h.png` | Grayscale raw concentration map (0–255) for quantitative reuse |
| `tortuosity_both_results.txt` | Full numeric summary |

---

## 8. Comparison with PoreSpy

| Feature | This code | PoreSpy `tortuosity_fd` |
|---------|-----------|-------------------------|
| Geometric tortuosity | Yes | No |
| Transport tortuosity | Yes (pure SciPy FD) | Yes (OpenPNM) |
| Pre-processing style | OpenCV / grain-watershed | User-supplied binary |
| Dependencies | OpenCV, scikit-image, SciPy | PoreSpy + OpenPNM |
| Visualisation of path | Yes (gold contour + path overlay) | Concentration field only |
| Suitable for small SEM crops | Excellent | Possible but heavier |

The transport values produced by this script follow the identical mathematical definition used by PoreSpy (\(\tau = \varepsilon / D_{\rm eff}\)).

---

## 9. Code structure (main functions)

| Function | Purpose |
|----------|---------|
| `preprocess()` | Gaussian blur + Otsu / adaptive threshold |
| `clean_binary()` | Morphological opening / closing + small-object removal |
| `geometric_tortuosity()` | Multi-start geodesic path search → \(\tau_{\rm geo}\) |
| `transport_tortuosity()` | Sparse finite-difference Laplace solver → \(\tau_{\rm trans}\) |
| `annotate()` | Gold pore contours + geodesic path + numeric labels on the original image |
| `visualise_concentration()` | Colour-mapped concentration field image (turbo) + gold labels |
| `analyse()` | Runs both tortuosities for one polarity / direction |
| `main()` | CLI, polarity selection, file output |

---

## 10. Citation

When using this code please cite **this repository** and, for the underlying computer-vision methodology, the papers below.

### Software / repository

```bibtex
@software{Nourazar2026TortousityGeotrans,
  author  = {Nourazar, Mehdi},
  title   = {tortousity-geometric-transport: Geometric and transport tortuosity from {SEM} images},
  year    = {2026},
  url     = {https://github.com/mehDN/tortousity-geometric-transport},
  note    = {GitHub repository}
}
```

Plain-text form:

> Mehdi Nourazar. *tortousity-geometric-transport: Geometric and transport tortuosity from SEM images* (2026).  
> https://github.com/mehDN/tortousity-geometric-transport

### Methodological references

```bibtex
@article{Nourazar2026CarbonTrapping,
  author  = {Nourazar, Mehdi},
  title   = {Carbon trapping at the solid--liquid interface in cemented carbides},
  journal = {Computational Materials Science},
  volume  = {262},
  pages   = {114388},
  year    = {2026},
  doi     = {10.1016/j.commatsci.2025.114388}
}

@article{Nourazar2025Premelting,
  author  = {Nourazar, Mehdi and Korzhavyi, Pavel A.},
  title   = {Premelting in dissolution of cemented carbides},
  journal = {Physical Review Materials},
  volume  = {9},
  pages   = {103404},
  year    = {2025},
  doi     = {10.1103/35tp-fss7}
}
```
