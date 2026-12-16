import type { ChartSide, ModelKey, NuclidesDataset, SplitType } from '../types/data';

export const ELEMENTS: readonly string[] = [
  'n', 'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
  'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca',
  'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
  'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr',
  'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn',
  'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd',
  'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb',
  'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
  'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th',
  'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm',
  'Md', 'No', 'Lr', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds',
  'Rg', 'Cn', 'Nh', 'Fl', 'Mc', 'Lv', 'Ts', 'Og', 'Uue', 'Ubn',
  'Ubu', 'Ubb', 'Ubt', 'Ubq', 'Ubp', 'Ubh',
];

export function nuclideKey(z: number, n: number): number {
  return z * 1000 + n;
}

export function elementSymbol(z: number): string {
  return ELEMENTS[z] ?? `Z${z}`;
}

export function formatNuclideName(z: number, n: number, el?: string): string {
  const a = z + n;
  return `${a}${el ?? elementSymbol(z)}`;
}

export function parseNuclideQuery(query: string): { z?: number; n?: number; a?: number; el?: string } | null {
  const q = query.trim();
  if (!q) return null;

  // Pattern: "Z=50 N=82" or "50,82" or "50 82"
  const znMatch = q.match(/^(?:z\s*[=:]\s*)?(\d{1,3})\s*[,;\s]\s*(?:n\s*[=:]\s*)?(\d{1,3})$/i);
  if (znMatch) {
    return { z: Number(znMatch[1]), n: Number(znMatch[2]) };
  }

  // Pattern: "100Sn" or "104Y"
  const aElMatch = q.match(/^(\d{1,3})\s*-?\s*([a-z]{1,3})$/i);
  if (aElMatch) {
    const a = Number(aElMatch[1]);
    const el = aElMatch[2].toLowerCase();
    const zIdx = ELEMENTS.findIndex((sym, idx) => idx > 0 && sym.toLowerCase() === el);
    if (zIdx > 0) {
      return { z: zIdx, n: a - zIdx, a, el: ELEMENTS[zIdx] };
    }
  }

  // Pattern: "Sn100" or "Sn-100"
  const elAMatch = q.match(/^([a-z]{1,3})\s*-?\s*(\d{1,3})$/i);
  if (elAMatch) {
    const el = elAMatch[1].toLowerCase();
    const a = Number(elAMatch[2]);
    const zIdx = ELEMENTS.findIndex((sym, idx) => idx > 0 && sym.toLowerCase() === el);
    if (zIdx > 0) {
      return { z: zIdx, n: a - zIdx, a, el: ELEMENTS[zIdx] };
    }
  }

  return null;
}

export interface NuclideStore {
  count: number;
  byKey: Map<number, number>;
  attnByKey: Map<number, number>;
  dataset: NuclidesDataset;
}

export function getBeExp(ds: NuclidesDataset, idx: number, preferAme26 = true): {
  val: number | null;
  sigma: number | null;
  source: 'AME2026' | 'AME2020/NEW23' | 'None';
} {
  const b26 = ds.columns.be26[idx];
  const b20 = ds.columns.be20[idx];
  if (preferAme26 && b26 !== null) {
    return { val: b26, sigma: ds.columns.s26[idx], source: 'AME2026' };
  }
  if (b20 !== null) {
    return { val: b20, sigma: ds.columns.s20[idx], source: 'AME2020/NEW23' };
  }
  if (b26 !== null) {
    return { val: b26, sigma: ds.columns.s26[idx], source: 'AME2026' };
  }
  return { val: null, sigma: null, source: 'None' };
}

export type DerivedKey = 'sn' | 's2n' | 'sp' | 's2p' | 'q_alpha' | 'q_beta' | 'delta_3n' | 'delta_2n';

export function computeDerivedValue(
  getBe: (z: number, n: number) => number | null,
  z: number,
  n: number,
  kind: DerivedKey,
  be4HeMeV: number,
  deltaNpMeV: number
): number | null {
  const b = getBe(z, n);
  if (b === null) return null;
  switch (kind) {
    case 'sn': {
      const bm = getBe(z, n - 1);
      return bm === null ? null : b - bm;
    }
    case 's2n': {
      const bm2 = getBe(z, n - 2);
      return bm2 === null ? null : b - bm2;
    }
    case 'sp': {
      const bm = getBe(z - 1, n);
      return bm === null ? null : b - bm;
    }
    case 's2p': {
      const bm2 = getBe(z - 2, n);
      return bm2 === null ? null : b - bm2;
    }
    case 'q_alpha': {
      const bd = getBe(z - 2, n - 2);
      return bd === null ? null : bd + be4HeMeV - b;
    }
    case 'q_beta': {
      const bd = getBe(z + 1, n - 1);
      return bd === null ? null : bd - b + deltaNpMeV;
    }
    case 'delta_3n': {
      const bm = getBe(z, n - 1);
      const bp = getBe(z, n + 1);
      if (bm === null || bp === null) return null;
      const sign = n % 2 === 0 ? 1 : -1;
      return 0.5 * sign * (2 * b - bm - bp);
    }
    case 'delta_2n': {
      const bm2 = getBe(z, n - 2);
      const bp2 = getBe(z, n + 2);
      if (bm2 === null || bp2 === null) return null;
      return 2 * b - bm2 - bp2;
    }
  }
}

export function computeDerivedSigma(
  getSigma: (z: number, n: number) => number | null,
  z: number,
  n: number,
  kind: DerivedKey
): number | null {
  const s = getSigma(z, n);
  if (s === null) return null;
  switch (kind) {
    case 'sn': {
      const sm = getSigma(z, n - 1);
      return sm === null ? null : Math.hypot(s, sm);
    }
    case 's2n': {
      const sm2 = getSigma(z, n - 2);
      return sm2 === null ? null : Math.hypot(s, sm2);
    }
    case 'sp': {
      const sm = getSigma(z - 1, n);
      return sm === null ? null : Math.hypot(s, sm);
    }
    case 's2p': {
      const sm2 = getSigma(z - 2, n);
      return sm2 === null ? null : Math.hypot(s, sm2);
    }
    case 'q_alpha': {
      const sd = getSigma(z - 2, n - 2);
      return sd === null ? null : Math.hypot(s, sd);
    }
    case 'q_beta': {
      const sd = getSigma(z + 1, n - 1);
      return sd === null ? null : Math.hypot(s, sd);
    }
    case 'delta_3n': {
      const sm = getSigma(z, n - 1);
      const sp = getSigma(z, n + 1);
      if (sm === null || sp === null) return null;
      return 0.5 * Math.hypot(2 * s, sm, sp);
    }
    case 'delta_2n': {
      const sm2 = getSigma(z, n - 2);
      const sp2 = getSigma(z, n + 2);
      if (sm2 === null || sp2 === null) return null;
      return Math.hypot(2 * s, sm2, sp2);
    }
  }
}

export function fmtMeV(val: number | null | undefined, digits = 3): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  return val.toFixed(digits);
}

export function fmtSignedMeV(val: number | null | undefined, digits = 3): string {
  if (val === null || val === undefined || !Number.isFinite(val)) return '—';
  const sign = val > 0 ? '+' : '';
  return `${sign}${val.toFixed(digits)}`;
}

export function splitBadgeLabel(split: SplitType, in147: boolean, blind125: boolean, dMin: number): string {
  if (split === 'Train') return 'AME2020 Train';
  if (split === 'Test') return 'NEW23 Test';
  if (blind125) return `AME2026 Blind (d=${dMin})`;
  if (in147) return `AME2026 New (d=${dMin})`;
  return dMin > 0 ? `Unlabelled (d=${dMin})` : 'Unlabelled';
}

export function formatChartSide(side: ChartSide): string {
  switch (side) {
    case 'train':
      return 'Training core';
    case 'p-rich':
      return 'Proton-rich side';
    case 'n-rich':
      return 'Neutron-rich side';
    case 'interior':
      return 'Interior gap';
    case 'other':
      return 'Superheavy / beyond Z=110';
  }
}

export function getModelMetricForNuclide(
  ds: NuclidesDataset,
  idx: number,
  model: ModelKey
): {
  bare: number;
  nmgat: number;
  sd: number;
  res26Nmgat: number | null;
  res26Bare: number | null;
  res20Nmgat: number | null;
  res20Bare: number | null;
} {
  const bare = ds.models[model].bare[idx];
  const nmgat = ds.models[model].nmgat[idx];
  const sd = ds.models[model].sd[idx];
  const b26 = ds.columns.be26[idx];
  const b20 = ds.columns.be20[idx];
  return {
    bare,
    nmgat,
    sd,
    res26Nmgat: b26 !== null ? nmgat - b26 : null,
    res26Bare: b26 !== null ? bare - b26 : null,
    res20Nmgat: b20 !== null ? nmgat - b20 : null,
    res20Bare: b20 !== null ? bare - b20 : null,
  };
}
