import type { ExportBackground, ManifestVersion, NuclidesDataset } from '../types/data';
import { formatNuclideName } from './physics';

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function buildNuclidesCsv(
  ds: NuclidesDataset,
  indices: number[],
  version: ManifestVersion
): string {
  const header = [
    `# NMGAT Explorer Export (${version.label})`,
    `# ${version.residualConvention}`,
    `# ${version.uqNote}`,
    [
      'Nuclide',
      'Element',
      'Z',
      'N',
      'A',
      'Split',
      'd_min_TrainA',
      'Chart_Side',
      'In_AME2026_New147',
      'In_AME2026_PureBlind125',
      'BE_AME2020_MeV',
      'sigma_AME2020_MeV',
      'BE_AME2026_MeV',
      'sigma_AME2026_MeV',
      'WS4_bare_MeV',
      'WS4_NMGAT_MeV',
      'WS4_Ensemble_SD_MeV',
      'WS4_NMGAT_Res26_MeV',
      'DZ_bare_MeV',
      'DZ_NMGAT_MeV',
      'DZ_Ensemble_SD_MeV',
      'DZ_NMGAT_Res26_MeV',
      'LDM_bare_MeV',
      'LDM_NMGAT_MeV',
      'LDM_Ensemble_SD_MeV',
      'LDM_NMGAT_Res26_MeV',
    ].join(','),
  ];

  const c = ds.columns;
  const m = ds.models;
  const lines = indices.map((i) => {
    const z = c.z[i];
    const n = c.n[i];
    const el = c.el[i];
    const be26 = c.be26[i];
    const fmt = (v: number | null) => (v === null ? '' : v.toFixed(6));
    const res = (pred: number) => (be26 === null ? '' : (pred - be26).toFixed(6));
    return [
      formatNuclideName(z, n, el),
      el,
      z,
      n,
      z + n,
      c.split[i],
      c.dMin[i],
      c.side[i],
      c.new147[i] ? 'true' : 'false',
      c.blind125[i] ? 'true' : 'false',
      fmt(c.be20[i]),
      fmt(c.s20[i]),
      fmt(be26),
      fmt(c.s26[i]),
      m.WS4.bare[i].toFixed(5),
      m.WS4.nmgat[i].toFixed(5),
      m.WS4.sd[i].toFixed(5),
      res(m.WS4.nmgat[i]),
      m.DZ.bare[i].toFixed(5),
      m.DZ.nmgat[i].toFixed(5),
      m.DZ.sd[i].toFixed(5),
      res(m.DZ.nmgat[i]),
      m.LDM.bare[i].toFixed(5),
      m.LDM.nmgat[i].toFixed(5),
      m.LDM.sd[i].toFixed(5),
      res(m.LDM.nmgat[i]),
    ].join(',');
  });

  return header.concat(lines).join('\n');
}

export function buildNuclidesJson(
  ds: NuclidesDataset,
  indices: number[],
  version: ManifestVersion
): string {
  const c = ds.columns;
  const m = ds.models;
  const records = indices.map((i) => {
    const z = c.z[i];
    const n = c.n[i];
    const be26 = c.be26[i];
    return {
      nuclide: formatNuclideName(z, n, c.el[i]),
      element: c.el[i],
      Z: z,
      N: n,
      A: z + n,
      split: c.split[i],
      dMin: c.dMin[i],
      chartSide: c.side[i],
      inAme2026New147: c.new147[i],
      inAme2026PureBlind125: c.blind125[i],
      BE_AME2020_MeV: c.be20[i],
      sigma_AME2020_MeV: c.s20[i],
      BE_AME2026_MeV: be26,
      sigma_AME2026_MeV: c.s26[i],
      WS4: {
        bare_MeV: m.WS4.bare[i],
        NMGAT_MeV: m.WS4.nmgat[i],
        ensemble_SD_MeV: m.WS4.sd[i],
      },
      DZ: {
        bare_MeV: m.DZ.bare[i],
        NMGAT_MeV: m.DZ.nmgat[i],
        ensemble_SD_MeV: m.DZ.sd[i],
      },
      LDM: {
        bare_MeV: m.LDM.bare[i],
        NMGAT_MeV: m.LDM.nmgat[i],
        ensemble_SD_MeV: m.LDM.sd[i],
      },
    };
  });

  return JSON.stringify(
    {
      version: version.label,
      residualConvention: version.residualConvention,
      uqNote: version.uqNote,
      count: records.length,
      nuclides: records,
    },
    null,
    2
  );
}

import { getRenderedTheme, type RenderedTheme } from './theme';

export function resolveExportPalette(
  bgMode: ExportBackground,
  themeOverride?: RenderedTheme
): {
  bg: string | null;
  chartBg: string;
  subtle: string;
  accentSoft: string;
  ink: string;
  muted: string;
  grid: string;
  border: string;
  accent: string;
  pos: string;
  neg: string;
  warn: string;
  unmeasured: string;
  hlPrimary: string;
  hlD2: string;
  hlHalo: string;
} {
  const effectiveTheme: RenderedTheme =
    bgMode === 'theme' ? (themeOverride ?? getRenderedTheme()) : 'light';

  if (effectiveTheme === 'dark') {
    return {
      bg: '#171d24',
      chartBg: '#131920',
      subtle: '#1e2630',
      accentSoft: '#173133',
      ink: '#e8edf2',
      muted: '#a1aebc',
      grid: '#27313c',
      border: '#435365',
      accent: '#52b7b8',
      pos: '#6cb8e6',
      neg: '#e87a86',
      warn: '#f0a45d',
      unmeasured: '#28313c',
      hlPrimary: '#fbbf24',
      hlD2: '#34d399',
      hlHalo: '#0b0f14',
    };
  }

  return {
    bg: bgMode === 'transparent' ? null : '#ffffff',
    chartBg: '#fcfbf8',
    subtle: '#f3f1ec',
    accentSoft: '#e6f2f2',
    ink: '#182026',
    muted: '#515e6b',
    grid: '#dde2e8',
    border: '#b8c2cd',
    accent: '#0f6a6b',
    pos: '#0c5f8a',
    neg: '#a62639',
    warn: '#9a4a00',
    unmeasured: '#e2e6eb',
    hlPrimary: '#d97706',
    hlD2: '#047857',
    hlHalo: '#ffffff',
  };
}

export function serializeSvgForExport(
  svgEl: SVGSVGElement,
  bgMode: ExportBackground
): string {
  const clone = svgEl.cloneNode(true) as SVGSVGElement;
  const vb = svgEl.getAttribute('viewBox') || `0 0 ${svgEl.clientWidth || 400} ${svgEl.clientHeight || 360}`;
  const [, , w, h] = vb.split(/\s+/).map(Number);

  const pal = resolveExportPalette(bgMode);
  const varMap: Record<string, string> = {
    '--text-primary': pal.ink,
    '--text-muted': pal.muted,
    '--bg-surface': pal.bg ?? '#ffffff',
    '--bg-subtle': pal.subtle,
    '--border-subtle': pal.grid,
    '--border-strong': pal.border,
    '--chart-grid': pal.grid,
    '--accent': pal.accent,
    '--accent-soft': pal.accentSoft,
    '--pos-text': pal.pos,
    '--neg-text': pal.neg,
    '--warn-text': pal.warn,
    '--chart-unmeasured': pal.unmeasured,
  };

  const resolveSvgPaint = (raw: string | null): string | null => {
    if (!raw) return null;
    return raw.replace(/var\((--[a-z0-9-]+)\)/gi, (full, name: string) => varMap[name] ?? full);
  };

  // Resolve CSS variables cleanly across all SVG nodes for standalone SVG & high-DPI PNG export
  const origNodes = svgEl.querySelectorAll('*');
  const cloneNodes = clone.querySelectorAll('*');
  origNodes.forEach((orig, idx) => {
    const target = cloneNodes[idx] as SVGElement | undefined;
    if (!target) return;
    if (orig.tagName === 'text' || orig.tagName === 'tspan') {
      const resolvedText = resolveSvgPaint(orig.getAttribute('fill'));
      target.setAttribute('fill', resolvedText || pal.ink);
      target.setAttribute('font-family', 'Arial, Helvetica, sans-serif');
    } else {
      const nextFill = resolveSvgPaint(orig.getAttribute('fill'));
      const nextStroke = resolveSvgPaint(orig.getAttribute('stroke'));
      if (nextFill) target.setAttribute('fill', nextFill);
      if (nextStroke) target.setAttribute('stroke', nextStroke);
    }
  });
  if (pal.bg && Number.isFinite(w) && Number.isFinite(h)) {
    const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    rect.setAttribute('x', '0');
    rect.setAttribute('y', '0');
    rect.setAttribute('width', String(w));
    rect.setAttribute('height', String(h));
    rect.setAttribute('fill', pal.bg);
    clone.insertBefore(rect, clone.firstChild);
  }

  clone.setAttribute('xmlns', 'http://www.w3.org/2000/svg');
  if (!clone.getAttribute('width') && Number.isFinite(w)) clone.setAttribute('width', String(w));
  if (!clone.getAttribute('height') && Number.isFinite(h)) clone.setAttribute('height', String(h));

  return '<?xml version="1.0" encoding="UTF-8"?>\n' + new XMLSerializer().serializeToString(clone);
}

export async function exportSvgAsPng(
  svgEl: SVGSVGElement,
  filename: string,
  scale: 2 | 4,
  bgMode: ExportBackground
): Promise<void> {
  const svgStr = serializeSvgForExport(svgEl, bgMode);
  const svgBlob = new Blob([svgStr], { type: 'image/svg+xml;charset=utf-8' });
  const url = URL.createObjectURL(svgBlob);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const i = new Image();
      i.onload = () => resolve(i);
      i.onerror = reject;
      i.src = url;
    });
    const vb = (svgEl.getAttribute('viewBox') || '').split(/\s+/).map(Number);
    const w = (vb.length === 4 && vb[2] > 0 ? vb[2] : svgEl.clientWidth || 600) * scale;
    const h = (vb.length === 4 && vb[3] > 0 ? vb[3] : svgEl.clientHeight || 400) * scale;
    const canvas = document.createElement('canvas');
    canvas.width = Math.round(w);
    canvas.height = Math.round(h);
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    const pngBlob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'));
    if (pngBlob) downloadBlob(pngBlob, filename);
  } finally {
    URL.revokeObjectURL(url);
  }
}
