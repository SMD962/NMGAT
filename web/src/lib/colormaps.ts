import type { ColormapKind } from '../types/data';

type RGB = [number, number, number];

// ColorBrewer RdBu 11-stop (colorblind-safe diverging: Red -> White -> Blue)
const RDBU_STOPS: RGB[] = [
  [103, 0, 31],
  [178, 24, 43],
  [214, 96, 77],
  [244, 165, 130],
  [253, 219, 199],
  [247, 247, 247],
  [209, 229, 240],
  [146, 197, 222],
  [67, 147, 195],
  [33, 102, 172],
  [5, 48, 97],
];

// Perceptually uniform & deuteranopia/protanopia-safe Cividis (9 stops)
const CIVIDIS_STOPS: RGB[] = [
  [0, 32, 76],
  [0, 52, 110],
  [57, 73, 108],
  [92, 96, 110],
  [124, 123, 120],
  [158, 150, 119],
  [194, 179, 107],
  [231, 209, 89],
  [254, 232, 56],
];

// Viridis (9 stops)
const VIRIDIS_STOPS: RGB[] = [
  [68, 1, 84],
  [72, 40, 120],
  [62, 74, 137],
  [49, 104, 142],
  [38, 130, 142],
  [31, 158, 137],
  [53, 183, 121],
  [109, 205, 89],
  [180, 222, 44],
  [253, 231, 37],
];

function lerpStops(stops: RGB[], t: number): RGB {
  const clamped = Math.max(0, Math.min(1, t));
  const scaled = clamped * (stops.length - 1);
  const idx = Math.floor(scaled);
  const frac = scaled - idx;
  if (idx >= stops.length - 1) return stops[stops.length - 1];
  const a = stops[idx];
  const b = stops[idx + 1];
  return [
    Math.round(a[0] + (b[0] - a[0]) * frac),
    Math.round(a[1] + (b[1] - a[1]) * frac),
    Math.round(a[2] + (b[2] - a[2]) * frac),
  ];
}

export function sampleColormap(kind: ColormapKind, t: number): string {
  const stops = kind === 'rdbu' ? RDBU_STOPS : kind === 'cividis' ? CIVIDIS_STOPS : VIRIDIS_STOPS;
  const [r, g, b] = lerpStops(stops, t);
  return `rgb(${r}, ${g}, ${b})`;
}

export function buildColormapLut(kind: ColormapKind, steps = 256): string[] {
  const out: string[] = new Array(steps);
  for (let i = 0; i < steps; i++) {
    out[i] = sampleColormap(kind, i / (steps - 1));
  }
  return out;
}

function srgbChannelToLinear(c255: number): number {
  const c = c255 / 255;
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

export function buildColormapRgbLut(kind: ColormapKind, steps = 256): { css: string; textInk: string }[] {
  const stops = kind === 'rdbu' ? RDBU_STOPS : kind === 'cividis' ? CIVIDIS_STOPS : VIRIDIS_STOPS;
  const out: { css: string; textInk: string }[] = new Array(steps);
  for (let i = 0; i < steps; i++) {
    const [r, g, b] = lerpStops(stops, i / (steps - 1));
    const relLum =
      0.2126 * srgbChannelToLinear(r) +
      0.7152 * srgbChannelToLinear(g) +
      0.0722 * srgbChannelToLinear(b);
    out[i] = {
      css: `rgb(${r}, ${g}, ${b})`,
      textInk: relLum > 0.179 ? '#111827' : '#ffffff',
    };
  }
  return out;
}

export function cssLinearGradient(kind: ColormapKind, stops = 11): string {
  const parts: string[] = [];
  for (let i = 0; i < stops; i++) {
    const t = i / (stops - 1);
    parts.push(`${sampleColormap(kind, t)} ${(t * 100).toFixed(1)}%`);
  }
  return `linear-gradient(to right, ${parts.join(', ')})`;
}
