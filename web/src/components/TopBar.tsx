import React, { useEffect, useMemo, useRef, useState } from 'react';
import { LAYER_SPECS } from '../lib/layers';
import { formatNuclideName, nuclideKey, parseNuclideQuery } from '../lib/physics';
import type { RenderedTheme } from '../lib/theme';
import type {
  ChartFilterState,
  ColorLayerKey,
  ManifestVersion,
  ModelKey,
  NuclidesDataset,
} from '../types/data';

interface TopBarProps {
  version: ManifestVersion;
  model: ModelKey;
  onModelChange: (m: ModelKey) => void;
  layer: ColorLayerKey;
  onLayerChange: (l: ColorLayerKey) => void;
  swipeEnabled: boolean;
  onToggleSwipe: () => void;
  nuclides: NuclidesDataset;
  byKey: Map<number, number>;
  onSelectNuclide: (z: number, n: number, zoomTo?: boolean) => void;
  filters: ChartFilterState;
  onFiltersChange: (next: ChartFilterState) => void;
  theme: RenderedTheme;
  onToggleTheme: () => void;
  onOpenExport: () => void;
  onOpenAbout: () => void;
  showGuide: boolean;
  onShowGuide: () => void;
  searchInputRef: React.RefObject<HTMLInputElement | null>;
}

const LAYER_GROUPS: readonly ('Predictions & Residuals' | 'Derived Observables' | 'GATv2 Attention' | 'Extrapolation')[] = [
  'Predictions & Residuals',
  'Derived Observables',
  'GATv2 Attention',
  'Extrapolation',
];

export const TopBar: React.FC<TopBarProps> = ({
  version,
  model,
  onModelChange,
  layer,
  onLayerChange,
  swipeEnabled,
  onToggleSwipe,
  nuclides,
  byKey,
  onSelectNuclide,
  filters,
  onFiltersChange,
  theme,
  onToggleTheme,
  onOpenExport,
  onOpenAbout,
  showGuide,
  onShowGuide,
  searchInputRef,
}) => {
  const [query, setQuery] = useState('');
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const [isComposing, setIsComposing] = useState(false);
  const formRef = useRef<HTMLFormElement>(null);

  const activeFilterCount =
    (filters.highlightAme2026 !== 'none' ? 1 : 0) +
    (filters.splitFilter !== 'all' ? 1 : 0) +
    (!filters.showMagicLines ? 1 : 0) +
    (!filters.showNequalsZ ? 1 : 0) +
    (filters.zMin > 8 || filters.zMax < 122 || filters.nMin > 8 || filters.nMax < 183 ? 1 : 0);

  const suggestions = useMemo(() => {
    const q = query.trim();
    if (!q) return [];
    const parsed = parseNuclideQuery(q);
    const out: { z: number; n: number; label: string; tag: string }[] = [];
    if (parsed?.z !== undefined && parsed?.n !== undefined) {
      const idx = byKey.get(nuclideKey(parsed.z, parsed.n));
      if (idx !== undefined) {
        const split = nuclides.columns.split[idx];
        out.push({
          z: parsed.z,
          n: parsed.n,
          label: formatNuclideName(parsed.z, parsed.n, nuclides.columns.el[idx]),
          tag: nuclides.columns.new147[idx] ? 'AME2026 New' : split,
        });
      }
    }
    const qLower = q.toLowerCase();
    for (let i = 0; i < nuclides.count && out.length < 10; i++) {
      const z = nuclides.columns.z[i];
      const n = nuclides.columns.n[i];
      const name = formatNuclideName(z, n, nuclides.columns.el[i]);
      if (name.toLowerCase().includes(qLower) || `${nuclides.columns.el[i].toLowerCase()}${z + n}`.includes(qLower)) {
        if (!out.some((item) => item.z === z && item.n === n)) {
          out.push({
            z,
            n,
            label: name,
            tag: nuclides.columns.new147[i] ? 'AME2026 New' : nuclides.columns.split[i],
          });
        }
      }
    }
    return out;
  }, [query, nuclides, byKey]);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (formRef.current && !formRef.current.contains(e.target as Node)) {
        setDropdownOpen(false);
      }
    };
    document.addEventListener('pointerdown', onDocClick);
    return () => document.removeEventListener('pointerdown', onDocClick);
  }, []);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (isComposing) return;
    if (suggestions.length > 0) {
      const first = suggestions[0];
      onSelectNuclide(first.z, first.n, true);
      setDropdownOpen(false);
      setQuery(first.label);
    }
  };

  return (
    <header className="topbar">
      <div className="brand">
        <h1>NMGAT</h1>
        <span className="brand-sub">Nuclear Mass Graph Attention</span>
      </div>

      <div className="topbar-controls">
        <div className="ctrl-group">
          <span className="ctrl-label" id="model-group-label">Model</span>
          <div className="segmented" role="group" aria-labelledby="model-group-label">
            {version.models.map((m) => (
              <button
                key={m}
                type="button"
                aria-pressed={model === m}
                onClick={() => onModelChange(m)}
              >
                {m}
              </button>
            ))}
          </div>
        </div>

        <div className="ctrl-group">
          <label className="ctrl-label" htmlFor="color-layer-select">Map</label>
          <select
            id="color-layer-select"
            className="select-ctrl"
            value={layer}
            disabled={swipeEnabled}
            onChange={(e) => onLayerChange(e.target.value as ColorLayerKey)}
          >
            {LAYER_GROUPS.map((grp) => (
              <optgroup key={grp} label={grp}>
                {LAYER_SPECS.filter((s) => s.group === grp).map((s) => (
                  <option key={s.key} value={s.key}>
                    {s.label}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        </div>

        <search>
          <form ref={formRef} className="search-form" onSubmit={handleSubmit}>
            <label htmlFor="nuclide-search" className="visually-hidden">
              Search nuclide by symbol or Z, N (shortcut slash)
            </label>
            <input
              ref={searchInputRef}
              id="nuclide-search"
              type="search"
              className="input-ctrl search-input"
              placeholder="100Sn, 104Y, 50,82"
              value={query}
              onFocus={() => setDropdownOpen(true)}
              onCompositionStart={() => setIsComposing(true)}
              onCompositionEnd={() => setIsComposing(false)}
              onChange={(e) => {
                setQuery(e.target.value);
                setDropdownOpen(true);
              }}
              onKeyDown={(e) => {
                if (e.key === 'Escape') {
                  setDropdownOpen(false);
                  setQuery('');
                }
              }}
              aria-label="Search nuclide"
              autoComplete="off"
            />
            {dropdownOpen && suggestions.length > 0 && (
              <ul className="search-results" role="listbox" aria-label="Matching nuclides">
                {suggestions.map((item) => (
                  <li key={`${item.z}-${item.n}`}>
                    <button
                      type="button"
                      onClick={() => {
                        onSelectNuclide(item.z, item.n, true);
                        setQuery(item.label);
                        setDropdownOpen(false);
                      }}
                    >
                      <span>
                        <strong>{item.label}</strong> <span className="ctrl-label">(Z={item.z}, N={item.n})</span>
                      </span>
                      <span className="ctrl-label">{item.tag}</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </form>
        </search>

        <button
          type="button"
          className="btn"
          aria-pressed={swipeEnabled}
          onClick={onToggleSwipe}
        >
          {swipeEnabled ? 'Exit Swipe' : 'Before / After'}
        </button>
      </div>

      <div className="topbar-actions">
        <button
          id="filters-trigger"
          type="button"
          className={activeFilterCount > 0 ? 'btn btn-filter-active' : 'btn'}
          popoverTarget="chart-filters-popover"
        >
          {activeFilterCount > 0 ? `Filters (${activeFilterCount})` : 'Filters'}
        </button>

        <div id="chart-filters-popover" popover="auto" className="filter-popover" aria-label="Chart overlays and filters">
          <div className="section-header">
            <h2 className="section-title">Chart Overlays &amp; Filters</h2>
            <button
              type="button"
              className="btn btn-sm"
              popoverTarget="chart-filters-popover"
              popoverTargetAction="hide"
            >
              Close
            </button>
          </div>

          <div className="filter-field">
            <label className="filter-row">
              <span>Show magic lines (8, 20, 28, 50, 82, 126, 184)</span>
              <input
                type="checkbox"
                checked={filters.showMagicLines}
                onChange={(e) => onFiltersChange({ ...filters, showMagicLines: e.target.checked })}
              />
            </label>
            <label className="filter-row">
              <span>Show N = Z line</span>
              <input
                type="checkbox"
                checked={filters.showNequalsZ}
                onChange={(e) => onFiltersChange({ ...filters, showNequalsZ: e.target.checked })}
              />
            </label>
          </div>

          <div className="filter-field">
            <label className="ctrl-label" htmlFor="filter-ame26">Highlight AME2026 New Nuclei</label>
            <select
              id="filter-ame26"
              className="select-ctrl"
              value={filters.highlightAme2026}
              onChange={(e) =>
                onFiltersChange({
                  ...filters,
                  highlightAme2026: e.target.value as ChartFilterState['highlightAme2026'],
                })
              }
            >
              <option value="none">None (standard outlines)</option>
              <option value="all_147">All 147 new AME2026 nuclei</option>
              <option value="blind_125">125 purely blind nuclides</option>
              <option value="d_ge_2">11 two-step extrapolations (d=2)</option>
              <option value="revised_6">6 revised NEW23 (&gt;50 keV)</option>
            </select>
          </div>

          <div className="filter-field">
            <label className="ctrl-label" htmlFor="filter-split">Visible Dataset Split</label>
            <select
              id="filter-split"
              className="select-ctrl"
              value={filters.splitFilter}
              onChange={(e) =>
                onFiltersChange({
                  ...filters,
                  splitFilter: e.target.value as ChartFilterState['splitFilter'],
                })
              }
            >
              <option value="all">All 7,775 nuclides</option>
              <option value="Train">AME2020 Train (2,456)</option>
              <option value="Test">NEW23 Test (23)</option>
              <option value="Unlabelled">Unlabelled / Extrapolated (5,296)</option>
            </select>
          </div>

          <div className="filter-field">
            <label className="ctrl-label" htmlFor="filter-seq-pal">Sequential Palette</label>
            <select
              id="filter-seq-pal"
              className="select-ctrl"
              value={filters.sequentialPalette}
              onChange={(e) =>
                onFiltersChange({
                  ...filters,
                  sequentialPalette: e.target.value as 'cividis' | 'viridis',
                })
              }
            >
              <option value="cividis">Cividis (colorblind-safe)</option>
              <option value="viridis">Viridis</option>
            </select>
          </div>

          <div className="form-grid-2">
            <div className="filter-field">
              <label className="ctrl-label" htmlFor="filter-zmin">Z min</label>
              <input
                id="filter-zmin"
                type="number"
                className="input-ctrl num"
                min={8}
                max={122}
                value={filters.zMin}
                onChange={(e) => onFiltersChange({ ...filters, zMin: Number(e.target.value) || 8 })}
              />
            </div>
            <div className="filter-field">
              <label className="ctrl-label" htmlFor="filter-zmax">Z max</label>
              <input
                id="filter-zmax"
                type="number"
                className="input-ctrl num"
                min={8}
                max={122}
                value={filters.zMax}
                onChange={(e) => onFiltersChange({ ...filters, zMax: Number(e.target.value) || 122 })}
              />
            </div>
            <div className="filter-field">
              <label className="ctrl-label" htmlFor="filter-nmin">N min</label>
              <input
                id="filter-nmin"
                type="number"
                className="input-ctrl num"
                min={8}
                max={183}
                value={filters.nMin}
                onChange={(e) => onFiltersChange({ ...filters, nMin: Number(e.target.value) || 8 })}
              />
            </div>
            <div className="filter-field">
              <label className="ctrl-label" htmlFor="filter-nmax">N max</label>
              <input
                id="filter-nmax"
                type="number"
                className="input-ctrl num"
                min={8}
                max={183}
                value={filters.nMax}
                onChange={(e) => onFiltersChange({ ...filters, nMax: Number(e.target.value) || 183 })}
              />
            </div>
          </div>

          <button
            type="button"
            className="btn btn-sm"
            onClick={() =>
              onFiltersChange({
                showMagicLines: true,
                showNequalsZ: true,
                highlightAme2026: 'none',
                splitFilter: 'all',
                zMin: 8,
                zMax: 122,
                nMin: 8,
                nMax: 183,
                sequentialPalette: 'cividis',
              })
            }
          >
            Reset Filters
          </button>
        </div>

        {!showGuide && (
          <button type="button" className="btn btn-ghost" onClick={onShowGuide}>
            Guide
          </button>
        )}

        <button
          type="button"
          className="btn btn-ghost"
          onClick={onToggleTheme}
          aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
        >
          <svg aria-hidden="true" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            {theme === 'dark' ? (
              <path d="M12 3v2m0 14v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M3 12h2m14 0h2M4.93 19.07l1.41-1.41m11.32-11.32 1.41-1.41M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8Z" />
            ) : (
              <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79Z" />
            )}
          </svg>
          <span>{theme === 'dark' ? 'Light' : 'Dark'}</span>
        </button>

        <button type="button" className="btn btn-ghost" onClick={onOpenExport}>
          Export
        </button>

        <button type="button" className="btn btn-ghost" onClick={onOpenAbout}>
          About &amp; Cite
        </button>
      </div>
    </header>
  );
};
