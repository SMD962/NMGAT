# NMGAT Interactive Explorer

Static companion web application for **Graph attention network for nuclear mass predictions with interpretable attention patterns**.

## Features

- **7,775-Nuclide Chart Explorer (Canvas 2D)**: Pan, zoom, search (`100Sn`, `104Y`, `50,82`), magic-number and $N=Z$ guides, colorblind-safe diverging (`RdBu`) and sequential (`Cividis` / `Viridis`) colormaps across residuals, Ensemble SD, separation/decay observables, and GATv2 attention ratios.
- **Before / After Swipe Divider**: Interactive split view comparing bare theoretical baseline residuals against NMGAT residuals on a locked symmetric scale.
- **3×3 Local Graph Attention Explorer (SVG)**: 200-seed averaged GATv2 attention weights (`Layer 1`, `Layer 2`, `2-Layer Average`) across `WS4`, `DZ`, and `LDM`, diagonal/axial ratio, Shannon entropy, drift vector, and Garvey–Kelson stencil overlay.
- **Isotopic / Isotonic / Isobaric Chain Plots**: Interactive comparison of `AME2020`, `AME2026`, `Bare`, and `NMGAT ± Ensemble SD` across binding residuals, separation energies, decay $Q$-values, $\Delta_{3n}$, and $\Delta_{2n}$ with an expandable wide dock.
- **AME2026 Prospective Benchmark**: Filterable validation across 147 new nuclides, 125 purely blind nuclides, 11 two-step extrapolations ($d=2$), revised NEW23 entries, and 6 derived observables.
- **Custom Query & Publication Export**: Export filtered nuclide subsets (`CSV` / `JSON`) and publication figures (`PNG` 2×/4× and vector `SVG`).

## Local Development

```bash
cd web
npm ci
npm run dev
```

## Production Build

```bash
cd web
VITE_BASE=/NMGAT/ npm run build
```
