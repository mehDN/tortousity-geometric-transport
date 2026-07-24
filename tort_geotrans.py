#!/usr/bin/env python3
"""
tortuosity_geometric_and_transport.py
-------------------------------------
Compute BOTH geometric and transport tortuosity from a 2-D SEM image.

Methodology style
-----------------
Pre-processing follows the same OpenCV pipeline used in:
  • grain-watershed repository[](https://github.com/mehDN/grain-watershed)
  • Nourazar, Comput. Mater. Sci. 262 (2026) 114388
  • Nourazar & Korzhavyi, Phys. Rev. Materials 9, 103404 (2025)

i.e. Gaussian blur → Otsu / adaptive threshold → morphological cleaning.

Definitions
-----------
1. Geometric tortuosity
       τ_geo = <L_geodesic> / L_Euclidean
   (multi-start shortest-path search through the pore phase)

2. Transport (diffusive) tortuosity
       τ_trans = ε / D_eff
   where D_eff is obtained by solving the steady-state diffusion equation
   (Laplace equation) on the pore voxels with finite differences.
   This is the same definition used by PoreSpy’s tortuosity_fd
   (with D0 = 1).

Both quantities are reported for the vertical and horizontal directions.

Usage
-----
    python tortuosity_geometric_and_transport.py -i 650.png
    python tortuosity_geometric_and_transport.py -i my_sem.png --direction both --n_paths 40
"""

import argparse
import os
import sys
import warnings
import numpy as np
import cv2
from scipy import sparse
from scipy.sparse.linalg import spsolve
from skimage.morphology import opening, closing, remove_small_objects, disk
from skimage.graph import route_through_array
from scipy.ndimage import binary_fill_holes, label as nd_label

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(
        description="Geometric + Transport tortuosity from SEM image "
                    "(OpenCV-style pipeline)"
    )
    ap.add_argument("-i", "--image", required=True,
                    help="Path to input SEM / microstructure image")
    ap.add_argument("-o", "--output_dir", default=".",
                    help="Directory for output files")
    ap.add_argument("--direction", choices=["vertical", "horizontal", "both"],
                    default="both",
                    help="Direction(s) for tortuosity evaluation")
    ap.add_argument("--min_pore_area", type=int, default=15,
                    help="Minimum connected pore area (pixels)")
    ap.add_argument("--invert", action="store_true",
                    help="Force inverted threshold polarity")
    ap.add_argument("--adaptive", action="store_true",
                    help="Use adaptive thresholding")
    ap.add_argument("--n_paths", type=int, default=30,
                    help="Number of random starts for geometric tortuosity")
    ap.add_argument("--seed", type=int, default=42,
                    help="Random seed")
    ap.add_argument("--auto_polarity", action="store_true", default=True,
                    help="Automatically test both polarities (default True)")
    return ap.parse_args()


# ---------------------------------------------------------------------------
# Pre-processing (identical spirit to grain-watershed)
# ---------------------------------------------------------------------------
def preprocess(gray, invert=False, adaptive=False):
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    if adaptive:
        thresh_type = cv2.THRESH_BINARY_INV if not invert else cv2.THRESH_BINARY
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            thresh_type, blockSize=31, C=5
        )
    else:
        flag = (cv2.THRESH_BINARY + cv2.THRESH_OTSU) if invert \
               else (cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        _, thresh = cv2.threshold(blurred, 0, 255, flag)
    return thresh


def clean_binary(binary, min_area=15):
    mask = binary > 0
    mask = opening(mask, disk(1))
    mask = closing(mask, disk(2))
    mask = binary_fill_holes(mask)
    mask = remove_small_objects(mask, min_size=min_area)
    return (mask.astype(np.uint8) * 255)


# ---------------------------------------------------------------------------
# Geometric tortuosity (shortest-path)
# ---------------------------------------------------------------------------
def geometric_tortuosity(pore_mask, direction="vertical", n_paths=30, seed=42):
    rng = np.random.default_rng(seed)
    h, w = pore_mask.shape
    pores = (pore_mask == 255)
    porosity = float(np.count_nonzero(pores) / pores.size)

    cost = np.where(pores, 1.0, 1e6).astype(np.float64)

    if direction == "vertical":
        L_eucl = float(h - 1)
        starts = [(0, c) for c in range(w) if pores[0, c]]
        ends = [(h - 1, c) for c in range(w) if pores[h - 1, c]]
    else:
        L_eucl = float(w - 1)
        starts = [(r, 0) for r in range(h) if pores[r, 0]]
        ends = [(r, w - 1) for r in range(h) if pores[r, w - 1]]

    if not starts or not ends:
        return np.nan, porosity, [], None

    n_sample = min(n_paths, len(starts))
    chosen = rng.choice(len(starts), size=n_sample, replace=False)
    starts = [starts[i] for i in chosen]

    path_lengths = []
    example_path = None

    for start in starts:
        if direction == "vertical":
            ends_sorted = sorted(ends, key=lambda p: abs(p[1] - start[1]))
        else:
            ends_sorted = sorted(ends, key=lambda p: abs(p[0] - start[0]))

        for end in ends_sorted[:8]:
            try:
                indices, weight = route_through_array(
                    cost, start, end, fully_connected=True, geometric=True
                )
                if weight < 1e5:
                    path_lengths.append(float(weight))
                    if example_path is None:
                        example_path = indices
                    break
            except Exception:
                continue

    if not path_lengths:
        return np.nan, porosity, [], None

    tau = float(np.mean(path_lengths)) / L_eucl
    return tau, porosity, path_lengths, example_path


# ---------------------------------------------------------------------------
# Transport tortuosity (finite-difference solution of Laplace equation)
# ---------------------------------------------------------------------------
def transport_tortuosity(pore_mask, direction="vertical"):
    """
    Solve ∇·(∇c) = 0 on the pore voxels with Dirichlet BCs on opposite faces.
    Returns τ_trans = ε / D_eff   (D0 = 1), matching PoreSpy’s definition.
    """
    pores = (pore_mask == 255)
    h, w = pores.shape
    porosity = float(np.count_nonzero(pores) / pores.size)

    if porosity < 1e-6:
        return np.nan, porosity, None

    # Keep only the percolating component that touches both faces
    labeled, nlab = nd_label(pores)
    if direction == "vertical":
        touch_in = set(labeled[0, :][labeled[0, :] > 0])
        touch_out = set(labeled[-1, :][labeled[-1, :] > 0])
    else:
        touch_in = set(labeled[:, 0][labeled[:, 0] > 0])
        touch_out = set(labeled[:, -1][labeled[:, -1] > 0])

    percolating_labels = touch_in & touch_out
    if not percolating_labels:
        return np.nan, porosity, None

    mask = np.isin(labeled, list(percolating_labels))
    eps = float(np.count_nonzero(mask) / mask.size)
    if eps < 1e-6:
        return np.nan, porosity, None

    # Map pore voxels to equation indices
    idx = -np.ones((h, w), dtype=int)
    pore_coords = np.argwhere(mask)
    n = len(pore_coords)
    if n < 2:
        return np.nan, porosity, None
    idx[mask] = np.arange(n)

    # Build sparse Laplacian (5-point stencil)
    rows, cols, data = [], [], []
    b = np.zeros(n)

    def add(i, j, val):
        rows.append(i)
        cols.append(j)
        data.append(val)

    for k, (r, c) in enumerate(pore_coords):
        # Boundary conditions
        is_inlet = (direction == "vertical" and r == 0) or \
                   (direction == "horizontal" and c == 0)
        is_outlet = (direction == "vertical" and r == h - 1) or \
                    (direction == "horizontal" and c == w - 1)

        if is_inlet:
            add(k, k, 1.0)
            b[k] = 1.0
            continue
        if is_outlet:
            add(k, k, 1.0)
            b[k] = 0.0
            continue

        # Interior stencil
        neighbours = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            rr, cc = r + dr, c + dc
            if 0 <= rr < h and 0 <= cc < w and mask[rr, cc]:
                neighbours.append(idx[rr, cc])

        if not neighbours:          # isolated (should not happen)
            add(k, k, 1.0)
            continue

        add(k, k, float(len(neighbours)))
        for nb in neighbours:
            add(k, nb, -1.0)

    A = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    try:
        conc = spsolve(A, b)
    except Exception:
        return np.nan, porosity, None

    # Reconstruct concentration field
    conc_img = np.full((h, w), np.nan)
    for k, (r, c) in enumerate(pore_coords):
        conc_img[r, c] = conc[k]

    # Effective diffusivity from inlet flux
    # Flux ≈ sum of (c_neighbour - c_inlet) over inlet face
    if direction == "vertical":
        inlet_rows = pore_coords[pore_coords[:, 0] == 0]
        L = h - 1
        A_cross = w
        flux = 0.0
        for r, c in inlet_rows:
            if r + 1 < h and mask[r + 1, c]:
                flux += (conc_img[r, c] - conc_img[r + 1, c])
    else:
        inlet_cols = pore_coords[pore_coords[:, 1] == 0]
        L = w - 1
        A_cross = h
        flux = 0.0
        for r, c in inlet_cols:
            if c + 1 < w and mask[r, c + 1]:
                flux += (conc_img[r, c] - conc_img[r, c + 1])

    if abs(flux) < 1e-12:
        return np.nan, porosity, conc_img

    # D_eff = flux * L / (A * ΔC)   with ΔC = 1
    Deff = flux * L / A_cross
    # Guard against numerical sign issues
    Deff = abs(Deff)
    if Deff < 1e-12:
        return np.nan, porosity, conc_img

    tau = eps / Deff
    return float(tau), float(eps), conc_img


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
# Annotation colour: RGB (252, 191, 73) → OpenCV BGR  (same as tort.py)
ANNOT_COLOR_BGR = (73, 191, 252)


def annotate(image_bgr, pore_mask, example_path, tau_geo, tau_trans, porosity,
             direction):
    """
    Draw pore outlines and tortuosity annotations over the original image.

    Everything (pore contours, geodesic path, τ_geo / τ_trans / ε text) is
    rendered in RGB (252, 191, 73), matching tort.py, so the raw SEM
    microstructure stays fully visible underneath.
    """
    vis = image_bgr.copy()
    color = ANNOT_COLOR_BGR

    # Contour line around every pore region (edge-style outline, not a fill)
    contours, _ = cv2.findContours(
        pore_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(vis, contours, -1, color, 1, cv2.LINE_AA)

    # Example geodesic path through the pore network
    if example_path is not None:
        pts = np.asarray(example_path, dtype=np.int32)
        for i in range(len(pts) - 1):
            # route_through_array returns (row, col); OpenCV wants (x, y)
            p1 = (int(pts[i][1]), int(pts[i][0]))
            p2 = (int(pts[i + 1][1]), int(pts[i + 1][0]))
            cv2.line(vis, p1, p2, color, 1, cv2.LINE_AA)

    # Numeric labels printed on the original image
    y = 18

    def put(txt):
        nonlocal y
        cv2.putText(vis, txt, (6, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 1, cv2.LINE_AA)
        y += 16

    put(f"dir = {direction}")
    put(f"eps  = {porosity*100:.1f}%")
    if not np.isnan(tau_geo):
        put(f"tau_geo   = {tau_geo:.3f}")
    else:
        put("tau_geo   = N/A")
    if not np.isnan(tau_trans):
        put(f"tau_trans = {tau_trans:.3f}")
    else:
        put("tau_trans = N/A")
    return vis


def visualise_concentration(image_bgr, conc, direction="", tau_trans=None,
                            porosity=None):
    """
    Build a colour-mapped concentration-field image for the results folder.

    Pore voxels are coloured by the steady-state concentration (turbo colormap:
    high c near inlet → low c near outlet). Solid is kept as the original SEM
    microstructure so the geometry stays readable. Gold labels match annotate().
    """
    if conc is None:
        return None

    h, w = conc.shape
    valid = np.isfinite(conc)
    if not np.any(valid):
        return None

    # Normalise concentration on pores only → 0…255 for applyColorMap
    c = conc.copy()
    c_valid = c[valid]
    c_min, c_max = float(c_valid.min()), float(c_valid.max())
    if c_max - c_min < 1e-12:
        c_norm = np.zeros((h, w), dtype=np.uint8)
    else:
        c_scaled = np.zeros((h, w), dtype=np.float64)
        c_scaled[valid] = (c[valid] - c_min) / (c_max - c_min)
        c_norm = (np.clip(c_scaled, 0.0, 1.0) * 255).astype(np.uint8)

    # Turbo (or Jet fallback) colour map on the pore phase
    cmap_flag = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)
    heat = cv2.applyColorMap(c_norm, cmap_flag)

    # Base = original image; replace pore pixels with the colour map
    vis = image_bgr.copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    vis[valid] = heat[valid]

    # Subtle blend so the underlying SEM texture remains slightly visible
    blended = cv2.addWeighted(vis, 0.82, image_bgr if image_bgr.ndim == 3
                              else cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR),
                              0.18, 0)
    # Keep solid phase purely as original (no false colour bleeding)
    solid = ~valid
    base = image_bgr if image_bgr.ndim == 3 else cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    blended[solid] = base[solid]
    vis = blended

    color = ANNOT_COLOR_BGR
    y = 18

    def put(txt):
        nonlocal y
        cv2.putText(vis, txt, (6, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 1, cv2.LINE_AA)
        y += 16

    put(f"concentration field  ({direction})")
    put(f"c: high (inlet) -> low (outlet)")
    if porosity is not None and not np.isnan(porosity):
        put(f"eps  = {porosity*100:.1f}%")
    if tau_trans is not None and not np.isnan(tau_trans):
        put(f"tau_trans = {tau_trans:.3f}")
    else:
        put("tau_trans = N/A")

    return vis


# ---------------------------------------------------------------------------
# Main analysis for one polarity
# ---------------------------------------------------------------------------
def analyse(gray, color, invert, adaptive, min_area, direction, n_paths, seed):
    binary = preprocess(gray, invert=invert, adaptive=adaptive)
    pore_mask = clean_binary(binary, min_area=min_area)

    tau_geo, por_geo, lengths, path = geometric_tortuosity(
        pore_mask, direction=direction, n_paths=n_paths, seed=seed
    )
    tau_trans, por_trans, conc = transport_tortuosity(pore_mask, direction)

    return {
        "mask": pore_mask,
        "tau_geo": tau_geo,
        "tau_trans": tau_trans,
        "porosity": por_geo,          # geometric porosity (before percolation trim)
        "por_eff": por_trans,         # effective porosity after percolation filter
        "lengths": lengths,
        "path": path,
        "conc": conc,
        "invert": invert
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    img = cv2.imread(args.image, cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f"Cannot read image: {args.image}")

    if img.ndim == 3 and img.shape[2] == 4:
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        color = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    elif img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        color = img.copy()
    else:
        gray = img.copy()
        color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    directions = ["vertical", "horizontal"] if args.direction == "both" \
                 else [args.direction]

    print("=" * 68)
    print("Geometric + Transport Tortuosity Analysis")
    print("OpenCV pre-processing  |  geodesic paths  |  finite-difference diffusion")
    print("=" * 68)
    print(f"Image                : {args.image}")
    print(f"Size (W × H)         : {gray.shape[1]} × {gray.shape[0]} px")
    print(f"Directions           : {args.direction}")
    print()

    results = {}

    for direction in directions:
        polarities = [args.invert] if not args.auto_polarity else [False, True]
        candidates = []
        for inv in polarities:
            res = analyse(gray, color, inv, args.adaptive,
                          args.min_pore_area, direction,
                          args.n_paths, args.seed)
            candidates.append(res)

        # Prefer polarity that yields finite transport tortuosity
        valid = [c for c in candidates if not np.isnan(c["tau_trans"])]
        if not valid:
            valid = [c for c in candidates if not np.isnan(c["tau_geo"])]
        best = min(valid, key=lambda c: c["tau_trans"] if not np.isnan(c["tau_trans"])
                   else c["tau_geo"]) if valid else candidates[0]

        results[direction] = best

        print(f"--- {direction.upper()} ---")
        print(f"  Polarity            : {'inverted' if best['invert'] else 'normal'}")
        print(f"  Porosity (geo)      : {best['porosity']*100:.2f} %")
        print(f"  Effective porosity  : {best['por_eff']*100:.2f} %"
              if not np.isnan(best['por_eff']) else "  Effective porosity  : N/A")
        print(f"  Geometric τ         : {best['tau_geo']:.4f}"
              if not np.isnan(best['tau_geo']) else "  Geometric τ         : FAILED")
        print(f"  Transport τ         : {best['tau_trans']:.4f}"
              if not np.isnan(best['tau_trans']) else "  Transport τ         : FAILED")
        if best["lengths"]:
            print(f"  Geo. paths used     : {len(best['lengths'])}")
        print()

        # Save outputs
        suffix = direction[0]
        cv2.imwrite(os.path.join(args.output_dir, f"pore_mask_{suffix}.png"),
                    best["mask"])

        vis = annotate(color, best["mask"], best["path"],
                       best["tau_geo"], best["tau_trans"],
                       best["porosity"], direction)
        cv2.imwrite(os.path.join(args.output_dir,
                                 f"tortuosity_annotated_{suffix}.png"), vis)

        # Concentration field image (colour-mapped, part of the result set)
        conc_vis = visualise_concentration(
            color, best["conc"], direction=direction,
            tau_trans=best["tau_trans"], porosity=best["por_eff"]
        )
        if conc_vis is not None:
            cv2.imwrite(os.path.join(args.output_dir,
                                     f"concentration_{suffix}.png"), conc_vis)
            # Also keep a raw grayscale float map for quantitative reuse
            c_raw = best["conc"].copy()
            c_raw = np.nan_to_num(c_raw, nan=0.0)
            c_gray = (np.clip(c_raw, 0.0, 1.0) * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(args.output_dir,
                                     f"concentration_raw_{suffix}.png"), c_gray)
        else:
            print(f"  (no concentration field for {direction})")

    # Summary file
    summary = os.path.join(args.output_dir, "tortuosity_both_results.txt")
    with open(summary, "w") as f:
        f.write("Geometric + Transport Tortuosity Results\n")
        f.write("========================================\n")
        f.write(f"Image               : {args.image}\n")
        f.write(f"Pre-processing      : OpenCV Gaussian + Otsu + morphology\n")
        f.write(f"Geometric method    : multi-start geodesic (skimage)\n")
        f.write(f"Transport method    : finite-difference Laplace solver\n")
        f.write(f"Transport definition: τ = ε / D_eff   (D0 = 1)\n\n")
        for d, res in results.items():
            f.write(f"Direction           : {d}\n")
            f.write(f"  Polarity          : {'inverted' if res['invert'] else 'normal'}\n")
            f.write(f"  Porosity          : {res['porosity']:.6f}\n")
            f.write(f"  Effective por.    : {res['por_eff']:.6f}\n")
            f.write(f"  Geometric τ       : {res['tau_geo']:.6f}\n")
            f.write(f"  Transport τ       : {res['tau_trans']:.6f}\n")
            f.write(f"  N geo paths       : {len(res['lengths'])}\n\n")

    print("=" * 68)
    print("Outputs written to:", os.path.abspath(args.output_dir))
    print("  pore_mask_*.png")
    print("  tortuosity_annotated_*.png")
    print("  concentration_*.png       (colour-mapped concentration field)")
    print("  concentration_raw_*.png   (grayscale raw concentration map)")
    print("  tortuosity_both_results.txt")
    print("=" * 68)


if __name__ == "__main__":
    main()
