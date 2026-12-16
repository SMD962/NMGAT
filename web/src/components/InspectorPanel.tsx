import React from 'react';
import type {
  Ame2026Summary,
  AttentionDataset,
  AttentionLayerView,
  ChainMode,
  ChainObservable,
  InspectorTab,
  ManifestData,
  ModelKey,
  NuclidesDataset,
} from '../types/data';
import { Ame2026Tab } from './Ame2026Tab';
import { ChainPlotTab } from './ChainPlotTab';
import { NuclideAttentionTab } from './NuclideAttentionTab';

interface InspectorPanelProps {
  activeTab: InspectorTab;
  onTabChange: (t: InspectorTab) => void;
  nuclides: NuclidesDataset;
  attention: AttentionDataset;
  ame2026: Ame2026Summary;
  manifest: ManifestData;
  byKey: Map<number, number>;
  attnByKey: Map<number, number>;
  model: ModelKey;
  selectedZ: number;
  selectedN: number;
  attnLayer: AttentionLayerView;
  onAttnLayerChange: (v: AttentionLayerView) => void;
  chainMode: ChainMode;
  chainObs: ChainObservable;
  onChainModeChange: (m: ChainMode) => void;
  onChainObsChange: (o: ChainObservable) => void;
  isChainDocked: boolean;
  onToggleChainDock: () => void;
  onSelectNuclide: (z: number, n: number, zoomTo?: boolean) => void;
  highlightAme2026: 'none' | 'all_147' | 'blind_125' | 'd_ge_2' | 'revised_6';
  onHighlightSubset: (f: 'none' | 'all_147' | 'blind_125' | 'd_ge_2' | 'revised_6') => void;
  attentionSvgRef: React.RefObject<SVGSVGElement | null>;
  chainSvgRef: React.RefObject<SVGSVGElement | null>;
}

const TABS: { id: InspectorTab; label: string }[] = [
  { id: 'attention', label: 'Nuclide & Attention' },
  { id: 'chains', label: 'Chains' },
  { id: 'ame2026', label: 'AME2026 Blind' },
];

export const InspectorPanel: React.FC<InspectorPanelProps> = ({
  activeTab,
  onTabChange,
  nuclides,
  attention,
  ame2026,
  manifest,
  byKey,
  attnByKey,
  model,
  selectedZ,
  selectedN,
  attnLayer,
  onAttnLayerChange,
  chainMode,
  chainObs,
  onChainModeChange,
  onChainObsChange,
  isChainDocked,
  onToggleChainDock,
  onSelectNuclide,
  highlightAme2026,
  onHighlightSubset,
  attentionSvgRef,
  chainSvgRef,
}) => {
  const handleTabKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    const idx = TABS.findIndex((t) => t.id === activeTab);
    if (e.key === 'ArrowRight') {
      const next = TABS[(idx + 1) % TABS.length];
      onTabChange(next.id);
    } else if (e.key === 'ArrowLeft') {
      const next = TABS[(idx - 1 + TABS.length) % TABS.length];
      onTabChange(next.id);
    }
  };

  return (
    <aside className="inspector-pane" aria-label="Nuclide Inspector">
      <div className="tablist" role="tablist" aria-label="Inspector sections" onKeyDown={handleTabKeyDown}>
        {TABS.map((tab) => (
          <button
            key={tab.id}
            id={`tab-${tab.id}`}
            type="button"
            role="tab"
            aria-selected={activeTab === tab.id}
            tabIndex={activeTab === tab.id ? 0 : -1}
            onClick={() => onTabChange(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </div>

      <div className="inspector-body">
        <div role="tabpanel" aria-labelledby="tab-attention" hidden={activeTab !== 'attention'}>
          {activeTab === 'attention' && (
            <NuclideAttentionTab
              nuclides={nuclides}
              attention={attention}
              manifest={manifest}
              byKey={byKey}
              attnByKey={attnByKey}
              model={model}
              selectedZ={selectedZ}
              selectedN={selectedN}
              attnLayer={attnLayer}
              onAttnLayerChange={onAttnLayerChange}
              onSelectNuclide={(z, n) => onSelectNuclide(z, n, false)}
              attentionSvgRef={attentionSvgRef}
            />
          )}
        </div>

        <div role="tabpanel" aria-labelledby="tab-chains" hidden={activeTab !== 'chains'}>
          {activeTab === 'chains' && (
            isChainDocked ? (
              <div className="notice-box">
                Chain comparison plot is expanded in the wide dock below the nuclear chart.{' '}
                <button type="button" className="btn btn-sm" onClick={onToggleChainDock}>
                  Return to Sidebar
                </button>
              </div>
            ) : (
              <ChainPlotTab
                nuclides={nuclides}
                manifest={manifest}
                byKey={byKey}
                model={model}
                selectedZ={selectedZ}
                selectedN={selectedN}
                chainMode={chainMode}
                chainObs={chainObs}
                onChainModeChange={onChainModeChange}
                onChainObsChange={onChainObsChange}
                onSelectNuclide={(z, n) => onSelectNuclide(z, n, false)}
                isDocked={false}
                onToggleDock={onToggleChainDock}
                chainSvgRef={chainSvgRef}
              />
            )
          )}
        </div>

        <div role="tabpanel" aria-labelledby="tab-ame2026" hidden={activeTab !== 'ame2026'}>
          {activeTab === 'ame2026' && (
            <Ame2026Tab
              nuclides={nuclides}
              summary={ame2026}
              model={model}
              selectedZ={selectedZ}
              selectedN={selectedN}
              highlightAme2026={highlightAme2026}
              onSelectNuclide={onSelectNuclide}
              onHighlightSubset={onHighlightSubset}
            />
          )}
        </div>
      </div>
    </aside>
  );
};
