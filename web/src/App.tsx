import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AboutDialog } from './components/AboutDialog';
import { ChainPlotTab } from './components/ChainPlotTab';
import { ExportDialog } from './components/ExportDialog';
import { InspectorPanel } from './components/InspectorPanel';
import { NuclideChartCanvas, type NuclideChartHandle } from './components/NuclideChartCanvas';
import { TopBar } from './components/TopBar';
import { computeLayerArray } from './lib/layers';
import { nuclideKey } from './lib/physics';
import {
  getRenderedTheme,
  getStoredTheme,
  syncColorSchemeMeta,
  toggleColorScheme,
  type RenderedTheme,
} from './lib/theme';
import { readUrlState, writeUrlState } from './lib/urlState';
import type {
  Ame2026Summary,
  AttentionDataset,
  AttentionLayerView,
  ChainMode,
  ChainObservable,
  ChartFilterState,
  ColorLayerKey,
  InspectorTab,
  ManifestData,
  ModelKey,
  NuclidesDataset,
} from './types/data';

interface LoadedBundle {
  manifest: ManifestData;
  nuclides: NuclidesDataset;
  attention: AttentionDataset;
  ame2026: Ame2026Summary;
}

export const App: React.FC = () => {
  const [bundle, setBundle] = useState<LoadedBundle | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const initialUrl = useMemo(() => readUrlState(), []);
  const [model, setModel] = useState<ModelKey>(initialUrl.model ?? 'WS4');
  const [layer, setLayer] = useState<ColorLayerKey>(initialUrl.layer ?? 'nmgat_res_26');
  const [selectedZ, setSelectedZ] = useState<number>(initialUrl.z ?? 50);
  const [selectedN, setSelectedN] = useState<number>(initialUrl.n ?? 50);
  const [activeTab, setActiveTab] = useState<InspectorTab>(initialUrl.tab ?? 'attention');
  const [swipeEnabled, setSwipeEnabled] = useState<boolean>(initialUrl.swipe ?? false);
  const [attnLayer, setAttnLayer] = useState<AttentionLayerView>(initialUrl.attnLayer ?? 'Combined');
  const [chainMode, setChainMode] = useState<ChainMode>(initialUrl.chainMode ?? 'isotopic');
  const [chainObs, setChainObs] = useState<ChainObservable>(initialUrl.chainObs ?? 's2n');
  const [isChainDocked, setIsChainDocked] = useState(false);

  const [filters, setFilters] = useState<ChartFilterState>({
    showMagicLines: true,
    showNequalsZ: true,
    highlightAme2026: 'none',
    splitFilter: 'all',
    zMin: 8,
    zMax: 122,
    nMin: 8,
    nMax: 183,
    sequentialPalette: 'cividis',
  });

  const [theme, setTheme] = useState<RenderedTheme>(() => getRenderedTheme());
  const [showGuide, setShowGuide] = useState(true);
  const [exportOpen, setExportOpen] = useState(false);
  const [aboutOpen, setAboutOpen] = useState(false);

  const chartRef = useRef<NuclideChartHandle>(null);
  const attentionSvgRef = useRef<SVGSVGElement | null>(null);
  const chainSvgRef = useRef<SVGSVGElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);

  // Sync theme with system changes & cross-tab storage
  useEffect(() => {
    const mq = window.matchMedia?.('(prefers-color-scheme: dark)');
    const onMqChange = () => {
      if (getStoredTheme() === null) {
        setTheme(getRenderedTheme());
      }
    };
    const onStorage = (e: StorageEvent) => {
      if (e.key === 'nmgat-color-scheme') {
        syncColorSchemeMeta(getStoredTheme());
        setTheme(getRenderedTheme());
      }
    };
    mq?.addEventListener('change', onMqChange);
    window.addEventListener('storage', onStorage);
    return () => {
      mq?.removeEventListener('change', onMqChange);
      window.removeEventListener('storage', onStorage);
    };
  }, []);

  // Load versioned dataset via manifest.json
  useEffect(() => {
    let cancelled = false;
    const base = import.meta.env.BASE_URL;
    async function load() {
      try {
        const manRes = await fetch(`${base}data/manifest.json`);
        if (!manRes.ok) throw new Error(`Failed to fetch manifest (${manRes.status})`);
        const manifest = (await manRes.json()) as ManifestData;
        const ver =
          manifest.versions.find((v) => v.id === manifest.defaultVersion) ?? manifest.versions[0];
        const [nucRes, attRes, ameRes] = await Promise.all([
          fetch(`${base}${ver.files.nuclides}`),
          fetch(`${base}${ver.files.attention}`),
          fetch(`${base}${ver.files.ame2026}`),
        ]);
        if (!nucRes.ok || !attRes.ok || !ameRes.ok) {
          throw new Error('Failed to fetch v1 dataset artifacts');
        }
        const [nuclides, attention, ame2026] = await Promise.all([
          nucRes.json() as Promise<NuclidesDataset>,
          attRes.json() as Promise<AttentionDataset>,
          ameRes.json() as Promise<Ame2026Summary>,
        ]);
        if (!cancelled) {
          setBundle({ manifest, nuclides, attention, ame2026 });
        }
      } catch (err) {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : String(err));
        }
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  // Global "/" shortcut to focus search
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== '/' || e.ctrlKey || e.metaKey || e.altKey) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      e.preventDefault();
      searchInputRef.current?.focus();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  // Sync URL deep-link state
  useEffect(() => {
    writeUrlState({
      z: selectedZ,
      n: selectedN,
      model,
      layer,
      tab: activeTab,
      swipe: swipeEnabled,
      attnLayer,
      chainMode,
      chainObs,
    });
  }, [selectedZ, selectedN, model, layer, activeTab, swipeEnabled, attnLayer, chainMode, chainObs]);

  const byKey = useMemo(() => {
    const map = new Map<number, number>();
    if (!bundle) return map;
    const { z, n } = bundle.nuclides.columns;
    for (let i = 0; i < bundle.nuclides.count; i++) {
      map.set(nuclideKey(z[i], n[i]), i);
    }
    return map;
  }, [bundle]);

  const attnByKey = useMemo(() => {
    const map = new Map<number, number>();
    if (!bundle) return map;
    const { z, n } = bundle.attention;
    for (let i = 0; i < bundle.attention.count; i++) {
      map.set(nuclideKey(z[i], n[i]), i);
    }
    return map;
  }, [bundle]);

  const layerValues = useMemo(() => {
    if (!bundle) return [];
    return computeLayerArray(
      bundle.nuclides,
      bundle.attention,
      bundle.manifest,
      byKey,
      attnByKey,
      model,
      layer
    );
  }, [bundle, byKey, attnByKey, model, layer]);

  const bareResValues = useMemo(() => {
    if (!bundle) return [];
    return computeLayerArray(
      bundle.nuclides,
      bundle.attention,
      bundle.manifest,
      byKey,
      attnByKey,
      model,
      'bare_res_26'
    );
  }, [bundle, byKey, attnByKey, model]);

  const nmgatResValues = useMemo(() => {
    if (!bundle) return [];
    return computeLayerArray(
      bundle.nuclides,
      bundle.attention,
      bundle.manifest,
      byKey,
      attnByKey,
      model,
      'nmgat_res_26'
    );
  }, [bundle, byKey, attnByKey, model]);

  const handleSelectNuclide = useCallback((z: number, n: number, zoomTo = false) => {
    setSelectedZ(z);
    setSelectedN(n);
    if (zoomTo) {
      chartRef.current?.zoomToNuclide(z, n);
    }
  }, []);

  if (loadError) {
    return (
      <main style={{ padding: '2rem', maxWidth: '640px', margin: 'auto' }}>
        <h1>NMGAT Explorer</h1>
        <div className="notice-box warn">Failed to load static prediction dataset: {loadError}</div>
      </main>
    );
  }

  if (!bundle) {
    return (
      <main style={{ padding: '2.5rem', display: 'grid', placeItems: 'center', minBlockSize: '100dvh' }}>
        <div style={{ textAlign: 'center' }}>
          <h1 style={{ margin: '0 0 0.5rem' }}>NMGAT Explorer</h1>
          <p className="nuclide-sub">Loading 7,775 nuclear mass predictions and 200-seed attention maps…</p>
          <progress aria-label="Loading datasets" style={{ marginTop: '0.75rem', width: '220px' }} />
        </div>
      </main>
    );
  }

  const version =
    bundle.manifest.versions.find((v) => v.id === bundle.manifest.defaultVersion) ??
    bundle.manifest.versions[0];

  return (
    <div className="app-shell">
      <TopBar
        version={version}
        model={model}
        onModelChange={setModel}
        layer={layer}
        onLayerChange={setLayer}
        swipeEnabled={swipeEnabled}
        onToggleSwipe={() => setSwipeEnabled((s) => !s)}
        nuclides={bundle.nuclides}
        byKey={byKey}
        onSelectNuclide={handleSelectNuclide}
        filters={filters}
        onFiltersChange={setFilters}
        theme={theme}
        onToggleTheme={() => setTheme(toggleColorScheme())}
        onOpenExport={() => setExportOpen(true)}
        onOpenAbout={() => setAboutOpen(true)}
        showGuide={showGuide}
        onShowGuide={() => setShowGuide(true)}
        searchInputRef={searchInputRef}
      />

      <main className="workbench-wrap">
        <div className={`workbench ${isChainDocked ? 'has-dock' : ''}`}>
          <NuclideChartCanvas
            ref={chartRef}
            nuclides={bundle.nuclides}
            manifest={bundle.manifest}
            byKey={byKey}
            model={model}
            layer={layer}
            values={layerValues}
            bareResValues={bareResValues}
            nmgatResValues={nmgatResValues}
            filters={filters}
            selectedZ={selectedZ}
            selectedN={selectedN}
            swipeEnabled={swipeEnabled}
            theme={theme}
            onSelectNuclide={(z, n) => handleSelectNuclide(z, n, false)}
            onClearHighlight={() => setFilters((f) => ({ ...f, highlightAme2026: 'none' }))}
            showGuide={showGuide}
            onDismissGuide={() => setShowGuide(false)}
            onSelectPreset={(preset) => {
              if (preset === 'ldm_swipe') {
                setModel('LDM');
                setSwipeEnabled(true);
                setFilters((f) => ({ ...f, highlightAme2026: 'none' }));
                setActiveTab('attention');
                chartRef.current?.resetView();
              } else if (preset === 'ame26_blind') {
                setModel('WS4');
                setSwipeEnabled(false);
                setLayer('abs_improvement_26');
                setFilters((f) => ({ ...f, highlightAme2026: 'blind_125' }));
                setActiveTab('ame2026');
                chartRef.current?.fitAme2026();
              } else {
                setModel('WS4');
                setSwipeEnabled(false);
                setLayer('attn_ratio_comb');
                setFilters((f) => ({ ...f, highlightAme2026: 'none' }));
                setActiveTab('attention');
                handleSelectNuclide(50, 50, true);
              }
            }}
          />

          <InspectorPanel
            activeTab={activeTab}
            onTabChange={setActiveTab}
            nuclides={bundle.nuclides}
            attention={bundle.attention}
            ame2026={bundle.ame2026}
            manifest={bundle.manifest}
            byKey={byKey}
            attnByKey={attnByKey}
            model={model}
            selectedZ={selectedZ}
            selectedN={selectedN}
            attnLayer={attnLayer}
            onAttnLayerChange={setAttnLayer}
            chainMode={chainMode}
            chainObs={chainObs}
            onChainModeChange={setChainMode}
            onChainObsChange={setChainObs}
            isChainDocked={isChainDocked}
            onToggleChainDock={() => setIsChainDocked((d) => !d)}
            onSelectNuclide={handleSelectNuclide}
            highlightAme2026={filters.highlightAme2026}
            onHighlightSubset={(hl) => setFilters((f) => ({ ...f, highlightAme2026: hl }))}
            attentionSvgRef={attentionSvgRef}
            chainSvgRef={chainSvgRef}
          />

          {isChainDocked && (
            <section className="chain-dock" aria-label="Expanded Chain Comparison Plot">
              <ChainPlotTab
                nuclides={bundle.nuclides}
                manifest={bundle.manifest}
                byKey={byKey}
                model={model}
                selectedZ={selectedZ}
                selectedN={selectedN}
                chainMode={chainMode}
                chainObs={chainObs}
                onChainModeChange={setChainMode}
                onChainObsChange={setChainObs}
                onSelectNuclide={(z, n) => handleSelectNuclide(z, n, false)}
                isDocked={true}
                onToggleDock={() => setIsChainDocked(false)}
                chainSvgRef={chainSvgRef}
              />
            </section>
          )}
        </div>
      </main>

      <ExportDialog
        open={exportOpen}
        onClose={() => setExportOpen(false)}
        version={version}
        model={model}
        nuclides={bundle.nuclides}
        byKey={byKey}
        exportChartPng={(scale, bg) => chartRef.current?.exportPng(scale, bg)}
        exportChartSvg={(bg) => chartRef.current?.exportSvg(bg) ?? null}
        getAttentionSvg={() => attentionSvgRef.current}
        getChainSvg={() => chainSvgRef.current}
      />

      <AboutDialog open={aboutOpen} onClose={() => setAboutOpen(false)} version={version} />
    </div>
  );
};
