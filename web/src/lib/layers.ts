import type {
  AttentionDataset,
  ColorLayerKey,
  ColormapKind,
  ManifestData,
  ModelKey,
  NuclidesDataset,
} from '../types/data';
import { computeDerivedValue, nuclideKey } from './physics';

export interface LayerSpec {
  key: ColorLayerKey;
  label: string;
  shortLabel: string;
  group: 'Predictions & Residuals' | 'Derived Observables' | 'GATv2 Attention' | 'Extrapolation';
  unit: string;
  diverging: boolean;
  centerValue?: number;
  defaultRange: [number, number];
  description: string;
}

export const LAYER_SPECS: readonly LayerSpec[] = [
  {
    key: 'nmgat_res_26',
    label: 'AI Prediction Error (E_pred − E_exp)',
    shortLabel: 'AI Error (vs AME2026)',
    group: 'Predictions & Residuals',
    unit: 'MeV',
    diverging: true,
    centerValue: 0,
    defaultRange: [-0.8, 0.8],
    description: 'Signed deviation vs AME2026 (or AME2020/NEW23 where AME2026 is absent). Grey = unmeasured.',
  },
  {
    key: 'bare_res_26',
    label: 'Physics Model Error (Before AI)',
    shortLabel: 'Physics Baseline Error',
    group: 'Predictions & Residuals',
    unit: 'MeV',
    diverging: true,
    centerValue: 0,
    defaultRange: [-1.5, 1.5],
    description: 'Signed deviation of the uncorrected theoretical baseline model against experiment.',
  },
  {
    key: 'abs_improvement_26',
    label: 'Error Reduction |Physics| − |AI|',
    shortLabel: 'Error Reduction (|Before| − |After|)',
    group: 'Predictions & Residuals',
    unit: 'MeV',
    diverging: true,
    centerValue: 0,
    defaultRange: [-0.8, 0.8],
    description: 'Blue (>0): AI reduces absolute error relative to the physics baseline. Red (<0): baseline closer.',
  },
  {
    key: 'ensemble_sd',
    label: 'AI Model Spread (200-seed SD)',
    shortLabel: 'Ensemble SD (200-seed)',
    group: 'Predictions & Residuals',
    unit: 'MeV',
    diverging: false,
    defaultRange: [0.02, 0.35],
    description: '200-seed NMGAT Ensemble SD (epistemic spread only; underestimates total extrapolation error).',
  },
  {
    key: 'be_per_a',
    label: 'Binding Energy per Nucleon (B/A)',
    shortLabel: 'Binding Energy B/A',
    group: 'Derived Observables',
    unit: 'MeV',
    diverging: false,
    defaultRange: [6.5, 8.8],
    description: 'Predicted total binding energy divided by mass number A.',
  },
  {
    key: 'sn',
    label: '1-Neutron Separation Energy (S_n)',
    shortLabel: '1-Neutron Sep. (S_n)',
    group: 'Derived Observables',
    unit: 'MeV',
    diverging: false,
    defaultRange: [0, 14],
    description: 'B_NMGAT(Z, N) − B_NMGAT(Z, N−1).',
  },
  {
    key: 's2n',
    label: '2-Neutron Separation Energy (S_2n)',
    shortLabel: '2-Neutron Sep. (S_2n)',
    group: 'Derived Observables',
    unit: 'MeV',
    diverging: false,
    defaultRange: [0, 26],
    description: 'B_NMGAT(Z, N) − B_NMGAT(Z, N−2). Highlights shell closures at N=20, 28, 50, 82, 126.',
  },
  {
    key: 'sp',
    label: '1-Proton Separation Energy (S_p)',
    shortLabel: '1-Proton Sep. (S_p)',
    group: 'Derived Observables',
    unit: 'MeV',
    diverging: false,
    defaultRange: [0, 14],
    description: 'B_NMGAT(Z, N) − B_NMGAT(Z−1, N).',
  },
  {
    key: 's2p',
    label: '2-Proton Separation Energy (S_2p)',
    shortLabel: '2-Proton Sep. (S_2p)',
    group: 'Derived Observables',
    unit: 'MeV',
    diverging: false,
    defaultRange: [0, 26],
    description: 'B_NMGAT(Z, N) − B_NMGAT(Z−2, N).',
  },
  {
    key: 'q_alpha',
    label: 'Alpha-Decay Energy (Q_α)',
    shortLabel: 'Alpha Decay (Q_α)',
    group: 'Derived Observables',
    unit: 'MeV',
    diverging: true,
    centerValue: 0,
    defaultRange: [-8, 12],
    description: 'B(Z−2, N−2) + B(4He) − B(Z, N). Positive values are energetically allowed.',
  },
  {
    key: 'q_beta',
    label: 'Beta-Minus Decay Energy (Q_β−)',
    shortLabel: 'Beta-Minus (Q_β−)',
    group: 'Derived Observables',
    unit: 'MeV',
    diverging: true,
    centerValue: 0,
    defaultRange: [-12, 16],
    description: 'B(Z+1, N−1) − B(Z, N) + Δ_np (0.782347 MeV).',
  },
  {
    key: 'attn_ratio_comb',
    label: 'Neighbor Focus: Diagonal vs Axial',
    shortLabel: 'Diag / Axial Focus',
    group: 'GATv2 Attention',
    unit: 'ratio',
    diverging: true,
    centerValue: 1,
    defaultRange: [0.65, 1.35],
    description: '200-seed mean diagonal neighbor weight / mean axial neighbor weight (3,564 small-graph nodes).',
  },
  {
    key: 'attn_ratio_l1',
    label: 'Layer 1 Focus: Diagonal vs Axial',
    shortLabel: 'L1 Diag / Axial Focus',
    group: 'GATv2 Attention',
    unit: 'ratio',
    diverging: true,
    centerValue: 1,
    defaultRange: [0.65, 1.35],
    description: 'Layer 1 GATv2 diagonal-to-axial attention ratio (3,564 small-graph nodes).',
  },
  {
    key: 'attn_ratio_l2',
    label: 'Layer 2 Focus: Diagonal vs Axial',
    shortLabel: 'L2 Diag / Axial Focus',
    group: 'GATv2 Attention',
    unit: 'ratio',
    diverging: true,
    centerValue: 1,
    defaultRange: [0.65, 1.35],
    description: 'Layer 2 GATv2 diagonal-to-axial attention ratio (3,564 small-graph nodes).',
  },
  {
    key: 'attn_entropy_l1',
    label: 'Layer 1 Attention Spread (Entropy H)',
    shortLabel: 'L1 Entropy H',
    group: 'GATv2 Attention',
    unit: 'nats',
    diverging: false,
    defaultRange: [1.3, 2.2],
    description: 'Shannon entropy of Layer 1 attention over present neighbors + self-loop (log(9) ≈ 2.197 max).',
  },
  {
    key: 'd_min',
    label: 'Extrapolation Steps from Training (d_min)',
    shortLabel: 'Extrap. Steps (d_min)',
    group: 'Extrapolation',
    unit: 'steps',
    diverging: false,
    defaultRange: [0, 8],
    description: 'Minimum Chebyshev lattice steps max(|ΔZ|, |ΔN|) to the nearest AME2020 TrainA nucleus.',
  },
];

export function getLayerSpec(key: ColorLayerKey): LayerSpec {
  return LAYER_SPECS.find((s) => s.key === key) ?? LAYER_SPECS[0];
}

export function getLayerColormap(spec: LayerSpec, seqPref: 'cividis' | 'viridis'): ColormapKind {
  return spec.diverging ? 'rdbu' : seqPref;
}

export function computeLayerArray(
  nuclides: NuclidesDataset,
  attention: AttentionDataset,
  manifest: ManifestData,
  byKey: Map<number, number>,
  attnByKey: Map<number, number>,
  model: ModelKey,
  layer: ColorLayerKey
): (number | null)[] {
  const count = nuclides.count;
  const out: (number | null)[] = new Array(count).fill(null);
  const { z, n, be20, be26, dMin } = nuclides.columns;
  const m = nuclides.models[model];
  const att = attention.models[model];
  const { be4HeMeV, deltaNpMeV } = manifest.constants;

  const getNmgatBe = (zz: number, nn: number): number | null => {
    const idx = byKey.get(nuclideKey(zz, nn));
    return idx === undefined ? null : m.nmgat[idx];
  };

  for (let i = 0; i < count; i++) {
    const zi = z[i];
    const ni = n[i];
    const expVal = be26[i] ?? be20[i];

    switch (layer) {
      case 'nmgat_res_26':
        out[i] = expVal !== null ? m.nmgat[i] - expVal : null;
        break;
      case 'bare_res_26':
        out[i] = expVal !== null ? m.bare[i] - expVal : null;
        break;
      case 'abs_improvement_26':
        out[i] = expVal !== null ? Math.abs(m.bare[i] - expVal) - Math.abs(m.nmgat[i] - expVal) : null;
        break;
      case 'ensemble_sd':
        out[i] = m.sd[i];
        break;
      case 'be_per_a':
        out[i] = m.nmgat[i] / (zi + ni);
        break;
      case 'sn':
        out[i] = computeDerivedValue(getNmgatBe, zi, ni, 'sn', be4HeMeV, deltaNpMeV);
        break;
      case 's2n':
        out[i] = computeDerivedValue(getNmgatBe, zi, ni, 's2n', be4HeMeV, deltaNpMeV);
        break;
      case 'sp':
        out[i] = computeDerivedValue(getNmgatBe, zi, ni, 'sp', be4HeMeV, deltaNpMeV);
        break;
      case 's2p':
        out[i] = computeDerivedValue(getNmgatBe, zi, ni, 's2p', be4HeMeV, deltaNpMeV);
        break;
      case 'q_alpha':
        out[i] = computeDerivedValue(getNmgatBe, zi, ni, 'q_alpha', be4HeMeV, deltaNpMeV);
        break;
      case 'q_beta':
        out[i] = computeDerivedValue(getNmgatBe, zi, ni, 'q_beta', be4HeMeV, deltaNpMeV);
        break;
      case 'attn_ratio_comb': {
        const ai = attnByKey.get(nuclideKey(zi, ni));
        out[i] = ai !== undefined ? att.ratioComb[ai] : null;
        break;
      }
      case 'attn_ratio_l1': {
        const ai = attnByKey.get(nuclideKey(zi, ni));
        out[i] = ai !== undefined ? att.ratioL1[ai] : null;
        break;
      }
      case 'attn_ratio_l2': {
        const ai = attnByKey.get(nuclideKey(zi, ni));
        out[i] = ai !== undefined ? att.ratioL2[ai] : null;
        break;
      }
      case 'attn_entropy_l1': {
        const ai = attnByKey.get(nuclideKey(zi, ni));
        out[i] = ai !== undefined ? att.entL1[ai] : null;
        break;
      }
      case 'd_min':
        out[i] = dMin[i];
        break;
    }
  }

  return out;
}

export function normalizeValueToT(val: number, spec: LayerSpec, range: [number, number]): number {
  if (spec.diverging && spec.centerValue !== undefined) {
    const c = spec.centerValue;
    const half = Math.max(Math.abs(range[1] - c), Math.abs(c - range[0]), 1e-6);
    const t = 0.5 + 0.5 * ((val - c) / half);
    return Math.max(0, Math.min(1, t));
  }
  const span = Math.max(range[1] - range[0], 1e-6);
  return Math.max(0, Math.min(1, (val - range[0]) / span));
}
