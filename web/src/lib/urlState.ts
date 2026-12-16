import type {
  AttentionLayerView,
  ChainMode,
  ChainObservable,
  ColorLayerKey,
  InspectorTab,
  ModelKey,
} from '../types/data';

export interface UrlAppState {
  z: number;
  n: number;
  model: ModelKey;
  layer: ColorLayerKey;
  tab: InspectorTab;
  swipe: boolean;
  attnLayer: AttentionLayerView;
  chainMode: ChainMode;
  chainObs: ChainObservable;
}

const VALID_MODELS = new Set<ModelKey>(['WS4', 'DZ', 'LDM']);
const VALID_TABS = new Set<InspectorTab>(['attention', 'chains', 'ame2026']);
const VALID_LAYERS = new Set<ColorLayerKey>([
  'nmgat_res_26',
  'bare_res_26',
  'abs_improvement_26',
  'ensemble_sd',
  'be_per_a',
  'sn',
  's2n',
  'sp',
  's2p',
  'q_alpha',
  'q_beta',
  'attn_ratio_comb',
  'attn_ratio_l1',
  'attn_ratio_l2',
  'attn_entropy_l1',
  'd_min',
]);

export function readUrlState(): Partial<UrlAppState> {
  if (typeof window === 'undefined') return {};
  const params = new URLSearchParams(window.location.search);
  const out: Partial<UrlAppState> = {};

  const z = Number(params.get('z'));
  const n = Number(params.get('n'));
  if (Number.isInteger(z) && z >= 8 && z <= 130) out.z = z;
  if (Number.isInteger(n) && n >= 8 && n <= 200) out.n = n;

  const model = params.get('model') as ModelKey | null;
  if (model && VALID_MODELS.has(model)) out.model = model;

  const layer = params.get('layer') as ColorLayerKey | null;
  if (layer && VALID_LAYERS.has(layer)) out.layer = layer;

  const tab = params.get('tab') as InspectorTab | null;
  if (tab && VALID_TABS.has(tab)) out.tab = tab;

  const swipe = params.get('swipe');
  if (swipe === '1' || swipe === 'true') out.swipe = true;
  if (swipe === '0' || swipe === 'false') out.swipe = false;

  const attn = params.get('attn') as AttentionLayerView | null;
  if (attn === 'L1' || attn === 'L2' || attn === 'Combined') out.attnLayer = attn;

  const chainMode = params.get('cmode') as ChainMode | null;
  if (chainMode === 'isotopic' || chainMode === 'isotonic' || chainMode === 'isobaric') {
    out.chainMode = chainMode;
  }

  const chainObs = params.get('cobs') as ChainObservable | null;
  if (chainObs) out.chainObs = chainObs;

  return out;
}

export function writeUrlState(state: UrlAppState): void {
  if (typeof window === 'undefined') return;
  const params = new URLSearchParams();
  params.set('z', String(state.z));
  params.set('n', String(state.n));
  params.set('model', state.model);
  params.set('layer', state.layer);
  params.set('tab', state.tab);
  if (state.swipe) params.set('swipe', '1');
  if (state.tab === 'attention' && state.attnLayer !== 'Combined') {
    params.set('attn', state.attnLayer);
  }
  if (state.tab === 'chains') {
    params.set('cmode', state.chainMode);
    params.set('cobs', state.chainObs);
  }
  const next = `${window.location.pathname}?${params.toString()}`;
  window.history.replaceState(null, '', next);
}
