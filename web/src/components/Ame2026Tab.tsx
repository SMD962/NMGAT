import React, { useEffect, useMemo, useState } from 'react';
import { fmtSignedMeV, formatNuclideName } from '../lib/physics';
import type {
  Ame2026Summary,
  AmeSubsetFilter,
  ModelKey,
  NuclidesDataset,
} from '../types/data';

interface Ame2026TabProps {
  nuclides: NuclidesDataset;
  summary: Ame2026Summary;
  model: ModelKey;
  selectedZ: number;
  selectedN: number;
  highlightAme2026: 'none' | 'all_147' | 'blind_125' | 'd_ge_2' | 'revised_6';
  onSelectNuclide: (z: number, n: number, zoomTo?: boolean) => void;
  onHighlightSubset: (filter: 'none' | 'all_147' | 'blind_125' | 'd_ge_2' | 'revised_6') => void;
}

type SortKey = 'a' | 'dMin' | 'bareErr' | 'nmgatErr' | 'gain';

export const Ame2026Tab: React.FC<Ame2026TabProps> = ({
  nuclides,
  summary,
  model,
  selectedZ,
  selectedN,
  highlightAme2026,
  onSelectNuclide,
  onHighlightSubset,
}) => {
  const [subset, setSubset] = useState<AmeSubsetFilter>('all_147');
  const [sortKey, setSortKey] = useState<SortKey>('gain');
  const [sortAsc, setSortAsc] = useState(false);

  useEffect(() => {
    if (highlightAme2026 !== 'none') {
      setSubset(highlightAme2026);
    }
  }, [highlightAme2026]);

  const activeSubsetObj = useMemo(() => {
    return summary.subsets.find((s) => s.id === subset) ?? summary.subsets[0];
  }, [summary, subset]);

  const activeStats = activeSubsetObj.models[model];

  const derivedForModel = useMemo(
    () => summary.derivedObservables.filter((d) => d.model === model),
    [summary, model]
  );

  const revisedKeySet = useMemo(() => {
    const s = new Set<string>();
    for (const r of summary.new23Revisions) {
      if (r.deltaBeMeV !== null && Math.abs(r.deltaBeMeV) > 0.05) {
        s.add(`${r.z}-${r.n}`);
      }
    }
    return s;
  }, [summary]);

  const rows = useMemo(() => {
    const c = nuclides.columns;
    const m = nuclides.models[model];
    const out: {
      z: number;
      n: number;
      a: number;
      name: string;
      dMin: number;
      bareErr: number;
      nmgatErr: number;
      sd: number;
      gain: number;
      rev: number | null;
      isBlind: boolean;
    }[] = [];

    for (let i = 0; i < nuclides.count; i++) {
      const z = c.z[i];
      const n = c.n[i];
      if (!c.new147[i] && subset !== 'revised_6') continue;
      if (subset === 'blind_125' && !c.blind125[i]) continue;
      if (subset === 'd_ge_2' && c.dMin[i] < 2) continue;
      if (subset === 'revised_6' && !revisedKeySet.has(`${z}-${n}`)) continue;

      const be26 = c.be26[i];
      if (be26 === null) continue;
      const bareErr = m.bare[i] - be26;
      const nmgatErr = m.nmgat[i] - be26;
      out.push({
        z,
        n,
        a: z + n,
        name: formatNuclideName(z, n, c.el[i]),
        dMin: c.dMin[i],
        bareErr,
        nmgatErr,
        sd: m.sd[i],
        gain: Math.abs(bareErr) - Math.abs(nmgatErr),
        rev: c.rev[i],
        isBlind: c.blind125[i],
      });
    }

    out.sort((a, b) => {
      const va = a[sortKey];
      const vb = b[sortKey];
      return sortAsc ? va - vb : vb - va;
    });
    return out;
  }, [nuclides, model, subset, revisedKeySet, sortKey, sortAsc]);

  const handleFilterPick = (next: AmeSubsetFilter) => {
    setSubset(next);
    onHighlightSubset(next);
  };

  const toggleSort = (k: SortKey) => {
    if (sortKey === k) setSortAsc(!sortAsc);
    else {
      setSortKey(k);
      setSortAsc(false);
    }
  };

  return (
    <div>
      <div className="section-header" style={{ flexWrap: 'wrap' }}>
        <h3 className="section-title">Prospective AME2026 Validation (Frozen TrainA)</h3>
        <button type="button" className="btn btn-sm btn-ghost" onClick={() => onHighlightSubset('none')}>
          Clear Map Highlight
        </button>
      </div>
      <p className="section-sub">
        Frozen models trained solely on pre-2020 masses tested blind on newly evaluated AME2026 nuclei.
      </p>

      <div className="quick-chips" style={{ marginBottom: '0.65rem' }}>
        {[
          { id: 'all_147' as AmeSubsetFilter, label: 'All 147 New' },
          { id: 'blind_125' as AmeSubsetFilter, label: 'Purely Blind 125' },
          { id: 'd_ge_2' as AmeSubsetFilter, label: 'd=2 Extrap. (11)' },
          { id: 'revised_6' as AmeSubsetFilter, label: 'Revised NEW23 (6)' },
        ].map((f) => (
          <button
            key={f.id}
            type="button"
            className="btn btn-sm"
            aria-pressed={subset === f.id}
            onClick={() => handleFilterPick(f.id)}
          >
            {f.label}
          </button>
        ))}
      </div>

      <div className="metric-strip">
        <div className="metric-item">
          <span className="metric-label">Bare {model} RMSD</span>
          <span className="metric-value num">{activeStats.bareRmsd.toFixed(3)} MeV</span>
        </div>
        <div className="metric-item">
          <span className="metric-label">{model}+NMGAT RMSD</span>
          <span className="metric-value num val-pos">{activeStats.nmgatRmsd.toFixed(3)} MeV</span>
        </div>
        <div className="metric-item">
          <span className="metric-label">Relative Reduction</span>
          <span className="metric-value num val-pos">−{activeStats.relImpPct.toFixed(1)}%</span>
        </div>
        <div className="metric-item">
          <span className="metric-label">Win Rate vs Bare</span>
          <span className="metric-value num">
            {activeStats.wins}/{activeStats.n} ({activeStats.winRatePct.toFixed(0)}%)
          </span>
        </div>
      </div>

      <div className="notice-box">
        <strong>Calibration check ({activeSubsetObj.label}):</strong> Mean Ensemble SD is{' '}
        <span className="num">{activeStats.meanSd.toFixed(3)} MeV</span>, yielding{' '}
        <span className="num">{activeStats.cov1sCombPct.toFixed(1)}%</span> 1σ coverage (combined with σ_exp;{' '}
        χ²_ν = <span className="num">{activeStats.chi2NuComb.toFixed(2)}</span>). Seed SD alone is under-dispersed for extrapolation error bars.
      </div>

      {/* Derived Observables summary */}
      <div className="section-block">
        <h3 className="section-title" style={{ marginBottom: '0.45rem' }}>
          Derived Mass-Surface Observables ({model} vs Bare)
        </h3>
        <div className="table-wrapper" tabIndex={0} role="region" aria-labelledby="ame-obs-cap">
          <table className="table-flat">
            <caption id="ame-obs-cap">Derived observables involving newly measured AME2026 nuclides</caption>
            <thead>
              <tr>
                <th scope="col">Obs.</th>
                <th scope="col">n</th>
                <th scope="col">Bare RMSD</th>
                <th scope="col">NMGAT RMSD</th>
                <th scope="col">Reduction</th>
              </tr>
            </thead>
            <tbody>
              {derivedForModel.map((d) => (
                <tr key={d.observable}>
                  <th scope="row">{d.observable.replace('_', ' ')}</th>
                  <td>{d.n}</td>
                  <td>{d.bareRmsd.toFixed(3)}</td>
                  <td><strong>{d.nmgatRmsd.toFixed(3)}</strong></td>
                  <td className="val-pos">−{d.relImpPct.toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Clickable Nuclide Table */}
      <div className="section-block">
        <div className="section-header">
          <h3 className="section-title">Nuclides in Subset ({rows.length})</h3>
          <span className="ctrl-label">Click row to inspect &amp; zoom</span>
        </div>
        <div className="table-scroll" tabIndex={0} role="region" aria-labelledby="ame-nuc-cap">
          <table className="table-flat">
            <caption id="ame-nuc-cap">AME2026 nuclide errors and improvements for {model}</caption>
            <thead>
              <tr>
                <th scope="col" aria-sort={sortKey === 'a' ? (sortAsc ? 'ascending' : 'descending') : 'none'}>
                  <button type="button" className="th-sort-btn align-start" onClick={() => toggleSort('a')}>
                    Nuclide {sortKey === 'a' ? (sortAsc ? '▲' : '▼') : ''}
                  </button>
                </th>
                <th scope="col" aria-sort={sortKey === 'dMin' ? (sortAsc ? 'ascending' : 'descending') : 'none'}>
                  <button type="button" className="th-sort-btn" onClick={() => toggleSort('dMin')}>
                    d_min {sortKey === 'dMin' ? (sortAsc ? '▲' : '▼') : ''}
                  </button>
                </th>
                <th scope="col" aria-sort={sortKey === 'bareErr' ? (sortAsc ? 'ascending' : 'descending') : 'none'}>
                  <button type="button" className="th-sort-btn" onClick={() => toggleSort('bareErr')}>
                    Bare Res {sortKey === 'bareErr' ? (sortAsc ? '▲' : '▼') : ''}
                  </button>
                </th>
                <th scope="col" aria-sort={sortKey === 'nmgatErr' ? (sortAsc ? 'ascending' : 'descending') : 'none'}>
                  <button type="button" className="th-sort-btn" onClick={() => toggleSort('nmgatErr')}>
                    NMGAT Res {sortKey === 'nmgatErr' ? (sortAsc ? '▲' : '▼') : ''}
                  </button>
                </th>
                <th scope="col" aria-sort={sortKey === 'gain' ? (sortAsc ? 'ascending' : 'descending') : 'none'}>
                  <button type="button" className="th-sort-btn" onClick={() => toggleSort('gain')}>
                    Gain {sortKey === 'gain' ? (sortAsc ? '▲' : '▼') : ''}
                  </button>
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const isSel = r.z === selectedZ && r.n === selectedN;
                return (
                  <tr
                    key={`${r.z}-${r.n}`}
                    className={`clickable ${isSel ? 'is-active' : ''}`}
                    onClick={() => onSelectNuclide(r.z, r.n, true)}
                  >
                    <th scope="row">
                      {r.name} {r.isBlind ? '' : '·23'}
                    </th>
                    <td>{r.dMin}</td>
                    <td>{fmtSignedMeV(r.bareErr, 3)}</td>
                    <td>{fmtSignedMeV(r.nmgatErr, 3)}</td>
                    <td className={r.gain > 0 ? 'val-pos' : 'val-neg'}>
                      {fmtSignedMeV(r.gain, 3)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="section-block">
        <h3 className="section-title" style={{ marginBottom: '0.35rem' }}>
          Notable AME2026 Highlights
        </h3>
        <p className="nuclide-sub" style={{ marginBottom: '0.45rem' }}>
          <strong>¹⁰⁴Y</strong> was revised by −1.198 MeV in AME2026, reducing frozen WS4+NMGAT residual from −1.211 MeV to −12.6 keV.{' '}
          <strong>¹¹⁵Tc</strong> from NEW23 reverted to estimated (<code>#</code>) in AME2026.{' '}
          <strong>¹⁰⁰Sn</strong> remains 825.162(240) MeV while ¹⁰¹Sn, ¹⁰⁵Te, and ¹⁰⁹Xe moved down by 0.416 MeV.
        </p>
        <div className="quick-chips">
          {[
            { label: '¹⁰⁴Y (−12.6 keV)', z: 39, n: 65 },
            { label: '²²Si (Z/N=8 edge)', z: 14, n: 8 },
            { label: '²⁸O (N=20 edge)', z: 8, n: 20 },
            { label: '¹³⁸Sn (d=2)', z: 50, n: 88 },
            { label: '²⁰⁴Pt (d=2)', z: 78, n: 126 },
          ].map((c) => (
            <button
              key={c.label}
              type="button"
              className="btn btn-sm"
              onClick={() => onSelectNuclide(c.z, c.n, true)}
            >
              {c.label}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
