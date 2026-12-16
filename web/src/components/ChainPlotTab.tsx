import React, { useMemo, useState } from 'react';
import { downloadBlob, exportSvgAsPng, serializeSvgForExport } from '../lib/exporters';
import {
  computeDerivedSigma,
  computeDerivedValue,
  fmtMeV,
  fmtSignedMeV,
  formatNuclideName,
  nuclideKey,
  type DerivedKey,
} from '../lib/physics';
import type {
  ChainMode,
  ChainObservable,
  ManifestData,
  ModelKey,
  NuclidesDataset,
} from '../types/data';

interface ChainPlotTabProps {
  nuclides: NuclidesDataset;
  manifest: ManifestData;
  byKey: Map<number, number>;
  model: ModelKey;
  selectedZ: number;
  selectedN: number;
  chainMode: ChainMode;
  chainObs: ChainObservable;
  onChainModeChange: (m: ChainMode) => void;
  onChainObsChange: (o: ChainObservable) => void;
  onSelectNuclide: (z: number, n: number) => void;
  isDocked: boolean;
  onToggleDock: () => void;
  chainSvgRef: React.RefObject<SVGSVGElement | null>;
}

interface ChainPoint {
  z: number;
  n: number;
  a: number;
  xVal: number;
  name: string;
  isNew147: boolean;
  bareVal: number | null;
  nmgatVal: number | null;
  nmgatSd: number | null;
  exp26Val: number | null;
  exp20Val: number | null;
}

const OBS_OPTIONS: { key: ChainObservable; label: string; unit: string }[] = [
  { key: 'residual26', label: 'Residual vs AME2026 (E_pred − E_exp)', unit: 'MeV' },
  { key: 'residual20', label: 'Residual vs AME2020/NEW23', unit: 'MeV' },
  { key: 'sn', label: 'One-Neutron Separation S_n', unit: 'MeV' },
  { key: 's2n', label: 'Two-Neutron Separation S_2n', unit: 'MeV' },
  { key: 'sp', label: 'One-Proton Separation S_p', unit: 'MeV' },
  { key: 's2p', label: 'Two-Proton Separation S_2p', unit: 'MeV' },
  { key: 'q_alpha', label: 'Alpha-Decay Q_α', unit: 'MeV' },
  { key: 'q_beta', label: 'Beta-Minus Q_β⁻', unit: 'MeV' },
  { key: 'delta_3n', label: 'Odd-Even Staggering Δ_3n', unit: 'MeV' },
  { key: 'delta_2n', label: 'Two-Neutron Shell Gap Δ_2n', unit: 'MeV' },
];

export const ChainPlotTab: React.FC<ChainPlotTabProps> = ({
  nuclides,
  manifest,
  byKey,
  model,
  selectedZ,
  selectedN,
  chainMode,
  chainObs,
  onChainModeChange,
  onChainObsChange,
  onSelectNuclide,
  isDocked,
  onToggleDock,
  chainSvgRef,
}) => {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const selectedA = selectedZ + selectedN;

  const points = useMemo<ChainPoint[]>(() => {
    const c = nuclides.columns;
    const mData = nuclides.models[model];
    const { be4HeMeV, deltaNpMeV } = manifest.constants;

    const getBare = (z: number, n: number) => {
      const i = byKey.get(nuclideKey(z, n));
      return i === undefined ? null : mData.bare[i];
    };
    const getNmgat = (z: number, n: number) => {
      const i = byKey.get(nuclideKey(z, n));
      return i === undefined ? null : mData.nmgat[i];
    };
    const getSd = (z: number, n: number) => {
      const i = byKey.get(nuclideKey(z, n));
      return i === undefined ? null : mData.sd[i];
    };
    const getExp26 = (z: number, n: number) => {
      const i = byKey.get(nuclideKey(z, n));
      return i === undefined ? null : c.be26[i];
    };
    const getExp20 = (z: number, n: number) => {
      const i = byKey.get(nuclideKey(z, n));
      return i === undefined ? null : c.be20[i];
    };

    const indices: number[] = [];
    for (let i = 0; i < nuclides.count; i++) {
      if (chainMode === 'isotopic' && c.z[i] === selectedZ) indices.push(i);
      else if (chainMode === 'isotonic' && c.n[i] === selectedN) indices.push(i);
      else if (chainMode === 'isobaric' && c.z[i] + c.n[i] === selectedA) indices.push(i);
    }

    const out: ChainPoint[] = indices.map((i) => {
      const z = c.z[i];
      const n = c.n[i];
      const a = z + n;
      const xVal = chainMode === 'isotopic' ? n : chainMode === 'isotonic' ? z : z;

      if (chainObs === 'residual26' || chainObs === 'residual20') {
        const expRef = chainObs === 'residual26' ? c.be26[i] ?? c.be20[i] : c.be20[i];
        return {
          z,
          n,
          a,
          xVal,
          name: formatNuclideName(z, n, c.el[i]),
          isNew147: c.new147[i],
          bareVal: expRef !== null ? mData.bare[i] - expRef : null,
          nmgatVal: expRef !== null ? mData.nmgat[i] - expRef : null,
          nmgatSd: expRef !== null ? mData.sd[i] : null,
          exp26Val: c.be26[i] !== null ? 0 : null,
          exp20Val: c.be20[i] !== null ? 0 : null,
        };
      }

      const dKey = chainObs as DerivedKey;
      return {
        z,
        n,
        a,
        xVal,
        name: formatNuclideName(z, n, c.el[i]),
        isNew147: c.new147[i],
        bareVal: computeDerivedValue(getBare, z, n, dKey, be4HeMeV, deltaNpMeV),
        nmgatVal: computeDerivedValue(getNmgat, z, n, dKey, be4HeMeV, deltaNpMeV),
        nmgatSd: computeDerivedSigma(getSd, z, n, dKey),
        exp26Val: computeDerivedValue(getExp26, z, n, dKey, be4HeMeV, deltaNpMeV),
        exp20Val: computeDerivedValue(getExp20, z, n, dKey, be4HeMeV, deltaNpMeV),
      };
    });

    out.sort((a, b) => a.xVal - b.xVal);
    return out;
  }, [nuclides, model, manifest.constants, byKey, chainMode, chainObs, selectedZ, selectedN, selectedA]);

  const validPoints = useMemo(
    () =>
      points.filter(
        (p) => p.bareVal !== null || p.nmgatVal !== null || p.exp26Val !== null || p.exp20Val !== null
      ),
    [points]
  );

  const svgW = isDocked ? 860 : 520;
  const svgH = isDocked ? 235 : 300;
  const pad = { l: 54, r: 18, t: 24, b: 36 };
  const plotW = svgW - pad.l - pad.r;
  const plotH = svgH - pad.t - pad.b;

  const { xMin, xMax, yMin, yMax } = useMemo(() => {
    if (validPoints.length === 0) return { xMin: 0, xMax: 10, yMin: -1, yMax: 1 };
    const xs = validPoints.map((p) => p.xVal);
    const ys: number[] = [];
    for (const p of validPoints) {
      if (p.bareVal !== null) ys.push(p.bareVal);
      if (p.nmgatVal !== null) {
        ys.push(p.nmgatVal + (p.nmgatSd ?? 0));
        ys.push(p.nmgatVal - (p.nmgatSd ?? 0));
      }
      if (p.exp26Val !== null) ys.push(p.exp26Val);
      if (p.exp20Val !== null) ys.push(p.exp20Val);
    }
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);
    const spanY = Math.max(maxY - minY, 0.4);
    return {
      xMin: Math.min(...xs) - 0.5,
      xMax: Math.max(...xs) + 0.5,
      yMin: minY - spanY * 0.1,
      yMax: maxY + spanY * 0.1,
    };
  }, [validPoints]);

  const toX = (x: number) => pad.l + ((x - xMin) / Math.max(1e-6, xMax - xMin)) * plotW;
  const toY = (y: number) => pad.t + plotH - ((y - yMin) / Math.max(1e-6, yMax - yMin)) * plotH;

  const buildPolyline = (getter: (p: ChainPoint) => number | null) => {
    const segs: string[] = [];
    let cur: string[] = [];
    for (const p of validPoints) {
      const v = getter(p);
      if (v === null || !Number.isFinite(v)) {
        if (cur.length > 1) segs.push(`M ${cur.join(' L ')}`);
        cur = [];
      } else {
        cur.push(`${toX(p.xVal).toFixed(1)},${toY(v).toFixed(1)}`);
      }
    }
    if (cur.length > 1) segs.push(`M ${cur.join(' L ')}`);
    return segs.join(' ');
  };

  const buildBandPath = () => {
    const upper: string[] = [];
    const lower: string[] = [];
    const chunks: string[] = [];
    const flush = () => {
      if (upper.length > 1) {
        chunks.push(`M ${upper.join(' L ')} L ${lower.reverse().join(' L ')} Z`);
      }
      upper.length = 0;
      lower.length = 0;
    };
    for (const p of validPoints) {
      if (p.nmgatVal === null || p.nmgatSd === null) {
        flush();
      } else {
        const x = toX(p.xVal).toFixed(1);
        upper.push(`${x},${toY(p.nmgatVal + p.nmgatSd).toFixed(1)}`);
        lower.push(`${x},${toY(p.nmgatVal - p.nmgatSd).toFixed(1)}`);
      }
    }
    flush();
    return chunks.join(' ');
  };

  const chainHeading =
    chainMode === 'isotopic'
      ? `Isotopic Chain Z = ${selectedZ} (${nuclides.columns.el[byKey.get(nuclideKey(selectedZ, selectedN)) ?? 0]})`
      : chainMode === 'isotonic'
        ? `Isotonic Chain N = ${selectedN}`
        : `Isobaric Chain A = ${selectedA}`;

  const xLabel =
    chainMode === 'isotopic' ? 'Neutron number N' : 'Proton number Z';

  const magicCheck =
    chainMode === 'isotopic'
      ? manifest.constants.magicN
      : manifest.constants.magicZ;

  const activePoint = hoveredIdx !== null ? validPoints[hoveredIdx] : validPoints.find((p) => p.z === selectedZ && p.n === selectedN);

  return (
    <div>
      <div className="section-header" style={{ flexWrap: 'wrap', gap: '0.45rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
          <h3 className="section-title">{chainHeading}</h3>
          <div className="segmented" role="group" aria-label="Chain axis">
            <button type="button" aria-pressed={chainMode === 'isotopic'} onClick={() => onChainModeChange('isotopic')}>
              Isotopic (Z)
            </button>
            <button type="button" aria-pressed={chainMode === 'isotonic'} onClick={() => onChainModeChange('isotonic')}>
              Isotonic (N)
            </button>
            <button type="button" aria-pressed={chainMode === 'isobaric'} onClick={() => onChainModeChange('isobaric')}>
              Isobaric (A)
            </button>
          </div>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', flexWrap: 'wrap' }}>
          <label className="visually-hidden" htmlFor="chain-obs-select">Chain observable</label>
          <select
            id="chain-obs-select"
            className="select-ctrl"
            value={chainObs}
            onChange={(e) => onChainObsChange(e.target.value as ChainObservable)}
          >
            {OBS_OPTIONS.map((o) => (
              <option key={o.key} value={o.key}>
                {o.label}
              </option>
            ))}
          </select>
          <button type="button" className="btn btn-sm" onClick={onToggleDock}>
            {isDocked ? 'Dock to Sidebar' : 'Expand to Wide Dock'}
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              if (chainSvgRef.current) {
                const s = serializeSvgForExport(chainSvgRef.current, 'paper');
                downloadBlob(new Blob([s], { type: 'image/svg+xml;charset=utf-8' }), `nmgat_chain_${model}_${chainMode}.svg`);
              }
            }}
          >
            SVG
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              if (chainSvgRef.current) {
                void exportSvgAsPng(chainSvgRef.current, `nmgat_chain_${model}_${chainMode}.png`, 2, 'paper');
              }
            }}
          >
            PNG
          </button>
        </div>
      </div>

      <p className="section-sub" style={{ marginTop: '0.2rem' }}>
        Solid line = {model}+NMGAT AI · Dashed = bare {model} baseline · Dots = AME2026 exp · Amber rings = 147 new AME2026 nuclei.
      </p>

      <svg
        ref={chainSvgRef}
        viewBox={`0 0 ${svgW} ${svgH}`}
        role="img"
        aria-label={`${chainHeading} ${chainObs} comparison curve`}
        style={{ width: '100%', height: 'auto', borderBlock: '1px solid var(--border-subtle)', background: 'transparent' }}
      >
        <title>{`${chainHeading} — ${chainObs} (${model})`}</title>

        {/* Grid lines */}
        {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
          const yVal = yMin + (yMax - yMin) * frac;
          const y = toY(yVal);
          return (
            <g key={frac}>
              <line x1={pad.l} y1={y} x2={svgW - pad.r} y2={y} stroke="var(--chart-grid)" strokeWidth="1" />
              <text x={pad.l - 6} y={y + 3} textAnchor="end" fontSize="10" fill="var(--text-muted)">
                {yVal.toFixed(1)}
              </text>
            </g>
          );
        })}

        {/* Zero line if inside range */}
        {yMin < 0 && yMax > 0 && (
          <line x1={pad.l} y1={toY(0)} x2={svgW - pad.r} y2={toY(0)} stroke="var(--border-strong)" strokeWidth="1" strokeDasharray="4 3" />
        )}

        {/* Magic number vertical guides */}
        {magicCheck
          .filter((mVal) => mVal >= xMin && mVal <= xMax)
          .map((mVal) => (
            <g key={mVal}>
              <line
                x1={toX(mVal)}
                y1={pad.t}
                x2={toX(mVal)}
                y2={svgH - pad.b}
                stroke="var(--border-strong)"
                strokeDasharray="3 3"
                strokeWidth="1"
              />
              <text x={toX(mVal)} y={pad.t - 6} textAnchor="middle" fontSize="9.5" fill="var(--text-muted)">
                {mVal}
              </text>
            </g>
          ))}

        {/* NMGAT +/- Ensemble SD band */}
        <path d={buildBandPath()} fill="var(--accent)" fillOpacity="0.18" />

        {/* Bare & NMGAT curves */}
        <path d={buildPolyline((p) => p.bareVal)} fill="none" stroke="var(--text-muted)" strokeWidth="1.6" strokeDasharray="5 3" />
        <path d={buildPolyline((p) => p.nmgatVal)} fill="none" stroke="var(--accent)" strokeWidth="2.2" />

        {/* Experimental points */}
        {validPoints.map((p, i) => {
          const isSel = p.z === selectedZ && p.n === selectedN;
          const cx = toX(p.xVal);
          return (
            <g
              key={`${p.z}-${p.n}`}
              style={{ cursor: 'pointer' }}
              onMouseEnter={() => setHoveredIdx(i)}
              onMouseLeave={() => setHoveredIdx(null)}
              onClick={() => onSelectNuclide(p.z, p.n)}
            >
              {p.nmgatVal !== null && (
                <circle
                  cx={cx}
                  cy={toY(p.nmgatVal)}
                  r={isSel ? 5 : 2.6}
                  fill={isSel ? 'var(--neg-text)' : 'var(--accent)'}
                  stroke={isSel ? 'var(--bg-surface)' : 'none'}
                  strokeWidth={isSel ? 1.5 : 0}
                />
              )}
              {p.exp26Val !== null && (
                <circle
                  cx={cx}
                  cy={toY(p.exp26Val)}
                  r={p.isNew147 ? 3.8 : 2.7}
                  fill={p.isNew147 ? 'var(--warn-text)' : 'var(--text-primary)'}
                />
              )}
              {p.exp26Val === null && p.exp20Val !== null && (
                <circle cx={cx} cy={toY(p.exp20Val)} r={2.5} fill="none" stroke="var(--text-primary)" strokeWidth="1.3" />
              )}
            </g>
          );
        })}

        {/* Axis border & X label */}
        <line x1={pad.l} y1={pad.t} x2={pad.l} y2={svgH - pad.b} stroke="var(--border-strong)" strokeWidth="1" />
        <line x1={pad.l} y1={svgH - pad.b} x2={svgW - pad.r} y2={svgH - pad.b} stroke="var(--border-strong)" strokeWidth="1" />
        <text x={pad.l + plotW / 2} y={svgH - 8} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="var(--text-muted)">
          {xLabel} (click any point to select nuclide)
        </text>
      </svg>

      <div className="filter-row" style={{ marginTop: '0.45rem', flexWrap: 'wrap', fontSize: '0.74rem' }}>
        <span className="num" style={{ minInlineSize: 0 }}>
          {activePoint ? (
            <>
              <strong>{activePoint.name}</strong> &middot; Bare: {fmtSignedMeV(activePoint.bareVal, 3)} &middot; NMGAT:{' '}
              {fmtSignedMeV(activePoint.nmgatVal, 3)} ± {fmtMeV(activePoint.nmgatSd, 3)} &middot; AME2026:{' '}
              {fmtMeV(activePoint.exp26Val, 3)} MeV
            </>
          ) : (
            'No points in range'
          )}
        </span>
        <span className="ctrl-label" style={{ whiteSpace: 'normal', minInlineSize: 0 }}>
          Solid teal: {model}+NMGAT ± SD &middot; Dashed grey: Bare {model} &middot; Dark dots: AME2026 (amber = new 147)
        </span>
      </div>
    </div>
  );
};
