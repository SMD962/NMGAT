export type ModelKey = 'WS4' | 'DZ' | 'LDM';

export type SplitType = 'Train' | 'Test' | 'Unlabelled';

export type ChartSide = 'train' | 'p-rich' | 'n-rich' | 'interior' | 'other';

export type ColorLayerKey =
  | 'nmgat_res_26'
  | 'bare_res_26'
  | 'abs_improvement_26'
  | 'ensemble_sd'
  | 'be_per_a'
  | 'sn'
  | 's2n'
  | 'sp'
  | 's2p'
  | 'q_alpha'
  | 'q_beta'
  | 'attn_ratio_comb'
  | 'attn_ratio_l1'
  | 'attn_ratio_l2'
  | 'attn_entropy_l1'
  | 'd_min';

export type ColormapKind = 'rdbu' | 'cividis' | 'viridis';

export type InspectorTab = 'attention' | 'chains' | 'ame2026';

export type AttentionLayerView = 'L1' | 'L2' | 'Combined';

export type ChainMode = 'isotopic' | 'isotonic' | 'isobaric';

export type ChainObservable =
  | 'residual26'
  | 'residual20'
  | 'sn'
  | 's2n'
  | 'sp'
  | 's2p'
  | 'q_alpha'
  | 'q_beta'
  | 'delta_3n'
  | 'delta_2n';

export type AmeSubsetFilter = 'all_147' | 'blind_125' | 'd_ge_2' | 'revised_6';

export type ExportBackground = 'paper' | 'transparent' | 'theme';

export interface ManifestVersion {
  id: string;
  label: string;
  subtitle: string;
  trainedOn: string;
  evaluatedOn: string[];
  models: ModelKey[];
  modelNotes: Record<ModelKey, string>;
  residualConvention: string;
  uqNote: string;
  attentionCoverageNote: string;
  files: {
    nuclides: string;
    attention: string;
    ame2026: string;
  };
}

export interface ManifestData {
  defaultVersion: string;
  versions: ManifestVersion[];
  constants: {
    be4HeMeV: number;
    deltaNpMeV: number;
    magicZ: number[];
    magicN: number[];
  };
}

export interface NuclidesDataset {
  version: string;
  count: number;
  columns: {
    z: number[];
    n: number[];
    el: string[];
    split: SplitType[];
    be20: (number | null)[];
    s20: (number | null)[];
    be26: (number | null)[];
    s26: (number | null)[];
    ame26Est: boolean[];
    new147: boolean[];
    blind125: boolean[];
    dMin: number[];
    side: ChartSide[];
    rev: (number | null)[];
  };
  models: Record<
    ModelKey,
    {
      bare: number[];
      nmgat: number[];
      sd: number[];
    }
  >;
}

export interface AttentionModelPayload {
  l1W: (number | null)[][];
  l2W: (number | null)[][];
  ratioL1: (number | null)[];
  ratioL2: (number | null)[];
  ratioComb: (number | null)[];
  selfL1: number[];
  selfL2: number[];
  entL1: number[];
  entL2: number[];
  driftZL1: (number | null)[];
  driftNL1: (number | null)[];
  driftZL2: (number | null)[];
  driftNL2: (number | null)[];
}

export interface AttentionDataset {
  version: string;
  count: number;
  dirs: [number, number][];
  z: number[];
  n: number[];
  deg: number[];
  unifZ: (number | null)[];
  unifN: (number | null)[];
  models: Record<ModelKey, AttentionModelPayload>;
}

export interface SubsetModelMetrics {
  n: number;
  bareRmsd: number;
  bareMae: number;
  nmgatRmsd: number;
  nmgatMae: number;
  relImpPct: number;
  wins: number;
  winRatePct: number;
  meanSd: number;
  cov1sModelPct: number;
  cov1sCombPct: number;
  cov2sCombPct: number;
  chi2NuModel: number;
  chi2NuComb: number;
  wilcoxonP: number | null;
}

export interface Ame2026Summary {
  subsets: {
    id: string;
    label: string;
    n: number;
    models: Record<ModelKey, SubsetModelMetrics>;
  }[];
  derivedObservables: {
    observable: string;
    model: ModelKey;
    n: number;
    bareRmsd: number;
    nmgatRmsd: number;
    bareMae: number;
    nmgatMae: number;
    relImpPct: number;
    wins: number;
    wilcoxonP: number | null;
  }[];
  sn100Region: {
    nuclide: string;
    z: number;
    n: number;
    ame20MeV: number;
    ame20Est: boolean;
    ame26MeV: number;
    ame26UncMeV: number;
    ws4BareMeV: number;
    trainAMeV: number;
    trainBMeV: number | null;
  }[];
  new23Revisions: {
    nuclide: string;
    z: number;
    n: number;
    a: number;
    be20MeV: number;
    sigma20MeV: number;
    be26MeV: number | null;
    sigma26MeV: number | null;
    ame26IsEstimated: boolean;
    ame26EstimatedBeMeV: number | null;
    deltaBeMeV: number | null;
    ws4NmgatErr26MeV: number | null;
    ws4NmgatErr20MeV: number;
  }[];
}

export interface ChartFilterState {
  showMagicLines: boolean;
  showNequalsZ: boolean;
  highlightAme2026: 'none' | 'all_147' | 'blind_125' | 'd_ge_2' | 'revised_6';
  splitFilter: 'all' | 'Train' | 'Test' | 'Unlabelled';
  zMin: number;
  zMax: number;
  nMin: number;
  nMax: number;
  sequentialPalette: 'cividis' | 'viridis';
}
