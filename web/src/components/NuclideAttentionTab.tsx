import React, { useMemo, useState } from 'react';
import {
  computeDerivedValue,
  fmtMeV,
  fmtSignedMeV,
  formatChartSide,
  formatNuclideName,
  getBeExp,
  getModelMetricForNuclide,
  nuclideKey,
  splitBadgeLabel,
} from '../lib/physics';
import { downloadBlob, serializeSvgForExport } from '../lib/exporters';
import type {
  AttentionDataset,
  AttentionLayerView,
  ManifestData,
  ModelKey,
  NuclidesDataset,
} from '../types/data';

interface NuclideAttentionTabProps {
  nuclides: NuclidesDataset;
  attention: AttentionDataset;
  manifest: ManifestData;
  byKey: Map<number, number>;
  attnByKey: Map<number, number>;
  model: ModelKey;
  selectedZ: number;
  selectedN: number;
  attnLayer: AttentionLayerView;
  onAttnLayerChange: (v: AttentionLayerView) => void;
  onSelectNuclide: (z: number, n: number) => void;
  attentionSvgRef: React.RefObject<SVGSVGElement | null>;
}

// Grid visual placement: Z increases UPWARD (row 0 = dZ=+1, row 2 = dZ=-1), N increases RIGHTWARD (col 0 = dN=-1, col 2 = dN=+1)
const GRID_CELLS: { dz: number; dn: number; slot: number; kind: 'self' | 'axial' | 'diag' }[] = [
  { dz: 1, dn: -1, slot: 6, kind: 'diag' },
  { dz: 1, dn: 0, slot: 1, kind: 'axial' },
  { dz: 1, dn: 1, slot: 5, kind: 'diag' },
  { dz: 0, dn: -1, slot: 4, kind: 'axial' },
  { dz: 0, dn: 0, slot: 0, kind: 'self' },
  { dz: 0, dn: 1, slot: 3, kind: 'axial' },
  { dz: -1, dn: -1, slot: 8, kind: 'diag' },
  { dz: -1, dn: 0, slot: 2, kind: 'axial' },
  { dz: -1, dn: 1, slot: 7, kind: 'diag' },
];

// One canonical Garvey-Kelson transverse 6-nuclide stencil inside 3x3:
// B(Z+1,N-1) - B(Z+1,N) + B(Z,N+1) - B(Z-1,N+1) + B(Z-1,N) - B(Z,N-1) ≈ 0
// Plus the center nucleus (0,0) context! We highlight the 6 GK stencil members around center:
const GK_OFFSETS = new Set(['1,-1', '1,0', '0,1', '-1,1', '-1,0', '0,-1']);

export const NuclideAttentionTab: React.FC<NuclideAttentionTabProps> = ({
  nuclides,
  attention,
  manifest,
  byKey,
  attnByKey,
  model,
  selectedZ,
  selectedN,
  attnLayer,
  onAttnLayerChange,
  onSelectNuclide,
  attentionSvgRef,
}) => {
  const [showGkOverlay, setShowGkOverlay] = useState(false);
  const [linkCopied, setLinkCopied] = useState(false);

  const idx = byKey.get(nuclideKey(selectedZ, selectedN));
  const attnIdx = attnByKey.get(nuclideKey(selectedZ, selectedN));

  const derived = useMemo(() => {
    if (idx === undefined) return [];
    const mArr = nuclides.models[model].nmgat;
    const getPred = (z: number, n: number) => {
      const i = byKey.get(nuclideKey(z, n));
      return i === undefined ? null : mArr[i];
    };
    const getExp = (z: number, n: number) => {
      const i = byKey.get(nuclideKey(z, n));
      return i === undefined ? null : nuclides.columns.be26[i] ?? nuclides.columns.be20[i];
    };
    const { be4HeMeV, deltaNpMeV } = manifest.constants;
    const defs: { key: 'sn' | 's2n' | 'sp' | 's2p' | 'q_alpha' | 'q_beta' | 'delta_3n' | 'delta_2n'; label: string }[] = [
      { key: 'sn', label: 'Sₙ (MeV)' },
      { key: 's2n', label: 'S₂ₙ (MeV)' },
      { key: 'sp', label: 'Sₚ (MeV)' },
      { key: 's2p', label: 'S₂ₚ (MeV)' },
      { key: 'q_alpha', label: 'Q_α (MeV)' },
      { key: 'q_beta', label: 'Q_β⁻ (MeV)' },
      { key: 'delta_3n', label: 'Δ₃ₙ (MeV)' },
      { key: 'delta_2n', label: 'Δ₂ₙ (MeV)' },
    ];
    return defs.map((d) => ({
      label: d.label,
      pred: computeDerivedValue(getPred, selectedZ, selectedN, d.key, be4HeMeV, deltaNpMeV),
      exp: computeDerivedValue(getExp, selectedZ, selectedN, d.key, be4HeMeV, deltaNpMeV),
    }));
  }, [idx, nuclides, model, byKey, manifest.constants, selectedZ, selectedN]);

  if (idx === undefined) {
    return <p>Select a nuclide on the nuclear chart to inspect predictions and attention weights.</p>;
  }

  const c = nuclides.columns;
  const name = formatNuclideName(selectedZ, selectedN, c.el[idx]);
  const aVal = selectedZ + selectedN;
  const expInfo = getBeExp(nuclides, idx, true);
  const splitLabel = splitBadgeLabel(c.split[idx], c.new147[idx], c.blind125[idx], c.dMin[idx]);
  const isMagicZ = manifest.constants.magicZ.includes(selectedZ);
  const isMagicN = manifest.constants.magicN.includes(selectedN);

  const attPayload = attention.models[model];
  const hasAttn = attnIdx !== undefined;
  let weights9: (number | null)[] = new Array(9).fill(null);
  let ratioVal: number | null = null;
  let selfVal: number | null = null;
  let entVal: number | null = null;
  let driftZVal: number | null = null;
  let driftNVal: number | null = null;

  if (hasAttn) {
    const w1 = attPayload.l1W[attnIdx];
    const w2 = attPayload.l2W[attnIdx];
    if (attnLayer === 'L1') {
      weights9 = w1;
      ratioVal = attPayload.ratioL1[attnIdx];
      selfVal = attPayload.selfL1[attnIdx];
      entVal = attPayload.entL1[attnIdx];
      driftZVal = attPayload.driftZL1[attnIdx];
      driftNVal = attPayload.driftNL1[attnIdx];
    } else if (attnLayer === 'L2') {
      weights9 = w2;
      ratioVal = attPayload.ratioL2[attnIdx];
      selfVal = attPayload.selfL2[attnIdx];
      entVal = attPayload.entL2[attnIdx];
      driftZVal = attPayload.driftZL2[attnIdx];
      driftNVal = attPayload.driftNL2[attnIdx];
    } else {
      weights9 = w1.map((v1, s) => (v1 !== null && w2[s] !== null ? (v1 + (w2[s] as number)) / 2 : null));
      ratioVal = attPayload.ratioComb[attnIdx];
      selfVal = (attPayload.selfL1[attnIdx] + attPayload.selfL2[attnIdx]) / 2;
      entVal = (attPayload.entL1[attnIdx] + attPayload.entL2[attnIdx]) / 2;
      const dz1 = attPayload.driftZL1[attnIdx];
      const dz2 = attPayload.driftZL2[attnIdx];
      const dn1 = attPayload.driftNL1[attnIdx];
      const dn2 = attPayload.driftNL2[attnIdx];
      driftZVal = dz1 !== null && dz2 !== null ? (dz1 + dz2) / 2 : null;
      driftNVal = dn1 !== null && dn2 !== null ? (dn1 + dn2) / 2 : null;
    }
  }

  const maxNbrW = Math.max(
    0.05,
    ...weights9.slice(1).map((w) => (w !== null ? w : 0))
  );

  const handleCopyDeepLink = async () => {
    try {
      await navigator.clipboard.writeText(window.location.href);
      setLinkCopied(true);
      setTimeout(() => setLinkCopied(false), 1800);
    } catch {
      setLinkCopied(false);
    }
  };

  return (
    <div>
      <div className="nuclide-hero">
        <div>
          <h2>
            <sup>{aVal}</sup>
            {c.el[idx]} <span className="ctrl-label">(Z={selectedZ}, N={selectedN})</span>
          </h2>
          <p className="nuclide-sub">
            {formatChartSide(c.side[idx])} &middot;{' '}
            {expInfo.val !== null ? (
              <>
                {expInfo.source} B = <strong className="num">{expInfo.val.toFixed(4)}</strong>
                {expInfo.sigma !== null ? ` ± ${expInfo.sigma.toFixed(4)}` : ''} MeV
              </>
            ) : (
              'Unmeasured (pure NMGAT extrapolation)'
            )}
          </p>
          <div className="badge-row">
            <span className={`badge ${c.new147[idx] ? 'badge-accent' : ''}`}>{splitLabel}</span>
            {isMagicZ && <span className="badge badge-accent">Magic Z={selectedZ}</span>}
            {isMagicN && <span className="badge badge-accent">Magic N={selectedN}</span>}
            {c.ame26Est[idx] && <span className="badge badge-warn">AME2026 # estimated</span>}
            {c.rev[idx] !== null && Math.abs(c.rev[idx]!) > 0.05 && (
              <span className="badge badge-warn">
                AME2026 revision: {fmtSignedMeV(c.rev[idx], 3)} MeV
              </span>
            )}
          </div>
        </div>
        <button type="button" className="btn btn-sm" onClick={() => void handleCopyDeepLink()}>
          {linkCopied ? 'Link Copied' : 'Copy Link'}
        </button>
      </div>

      {/* 3-model predictions table */}
      <div className="section-block">
        <div className="section-header">
          <h3 className="section-title">Binding Energy Predictions Across Models (MeV)</h3>
          <span className="ctrl-label">Residual = E_pred − E_exp</span>
        </div>
        <p className="section-sub">Bare physics-model prediction vs NMGAT AI correction (values closest to zero are better).</p>
        <div className="table-wrapper" tabIndex={0} role="region" aria-labelledby="model-comp-cap">
          <table className="table-flat">
            <caption id="model-comp-cap">
              Comparison of bare theory, NMGAT 200-seed mean, Ensemble SD, and residuals for {name}
            </caption>
            <thead>
              <tr>
                <th scope="col">Model</th>
                <th scope="col">Bare</th>
                <th scope="col">NMGAT</th>
                <th scope="col">Ens. SD</th>
                <th scope="col">Bare Res</th>
                <th scope="col">NMGAT Res</th>
              </tr>
            </thead>
            <tbody>
              {(['WS4', 'DZ', 'LDM'] as ModelKey[]).map((mKey) => {
                const met = getModelMetricForNuclide(nuclides, idx, mKey);
                const rBare = met.res26Bare ?? met.res20Bare;
                const rNmg = met.res26Nmgat ?? met.res20Nmgat;
                const improved =
                  rBare !== null && rNmg !== null && Math.abs(rNmg) < Math.abs(rBare);
                return (
                  <tr key={mKey} className={model === mKey ? 'is-active' : undefined}>
                    <th scope="row">{mKey}</th>
                    <td>{fmtMeV(met.bare, 3)}</td>
                    <td><strong>{fmtMeV(met.nmgat, 3)}</strong></td>
                    <td>{fmtMeV(met.sd, 3)}</td>
                    <td>{fmtSignedMeV(rBare, 3)}</td>
                    <td className={improved ? 'val-pos' : rNmg !== null ? 'val-neg' : undefined}>
                      {fmtSignedMeV(rNmg, 3)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="nuclide-sub" style={{ marginTop: '0.45rem' }}>
          <strong>Note:</strong> Ensemble SD reflects 200-seed initialization spread, not calibrated total extrapolation uncertainty.
        </p>
      </div>

      {/* 3x3 Local Graph Attention Explorer */}
      <div className="section-block">
        <div className="section-header" style={{ flexWrap: 'wrap' }}>
          <h3 className="section-title">3×3 Local GATv2 Attention ({model}, 200-Seed Mean)</h3>
          <div style={{ display: 'flex', gap: '0.35rem', alignItems: 'center', flexWrap: 'wrap' }}>
            <div className="segmented" role="group" aria-label="Attention layer view">
              {(['L1', 'L2', 'Combined'] as AttentionLayerView[]).map((lv) => (
                <button
                  key={lv}
                  type="button"
                  aria-pressed={attnLayer === lv}
                  onClick={() => onAttnLayerChange(lv)}
                >
                  {lv === 'Combined' ? '2L Avg' : lv}
                </button>
              ))}
            </div>
            {hasAttn && (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  if (attentionSvgRef.current) {
                    const s = serializeSvgForExport(attentionSvgRef.current, 'paper');
                    downloadBlob(
                      new Blob([s], { type: 'image/svg+xml;charset=utf-8' }),
                      `nmgat_attn_${name}_${model}_${attnLayer}.svg`
                    );
                  }
                }}
              >
                SVG
              </button>
            )}
          </div>
        </div>

        {!hasAttn ? (
          <div className="notice-box">
            <strong>{name}</strong> lies outside the 3,564-node training/validation graph (it is one of the 4,211 enlarged-graph-only
            extrapolated nuclides). Predictions above are evaluated on the frozen global graph, while 200-seed GATv2 attention weights are
            tabulated on the 3,564-node graph.
          </div>
        ) : (
          <>
            <p className="section-sub">
              How strongly the AI weights each neighbor (3×3 grid around {name}). Higher diagonal weight tracks neutron-proton pairing/quadrupole correlations; click any neighbor box to jump.
            </p>
            <div className="metric-strip">
              <div className="metric-item">
                <span className="metric-label">Diag / Axial Focus</span>
                <span className="metric-value num">{ratioVal !== null ? ratioVal.toFixed(3) : '—'}</span>
              </div>
              <div className="metric-item">
                <span className="metric-label">Self-Weight α₀</span>
                <span className="metric-value num">{selfVal !== null ? `${(selfVal * 100).toFixed(1)}%` : '—'}</span>
              </div>
            </div>

            <details className="flat-disclosure" style={{ marginBottom: '0.5rem' }}>
              <summary>More attention stats &amp; Garvey–Kelson stencil</summary>
              <div className="metric-strip">
                <div className="metric-item">
                  <span className="metric-label">Entropy H (nats)</span>
                  <span className="metric-value num">{entVal !== null ? entVal.toFixed(3) : '—'}</span>
                </div>
                <div className="metric-item">
                  <span className="metric-label">Drift (ΔZ, ΔN)</span>
                  <span className="metric-value num">
                    {driftZVal !== null && driftNVal !== null
                      ? `(${driftZVal >= 0 ? '+' : ''}${driftZVal.toFixed(2)}, ${driftNVal >= 0 ? '+' : ''}${driftNVal.toFixed(2)})`
                      : '—'}
                  </span>
                </div>
              </div>
              <label style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem', fontSize: '0.76rem' }}>
                <input
                  type="checkbox"
                  checked={showGkOverlay}
                  onChange={(e) => setShowGkOverlay(e.target.checked)}
                />
                <span>Overlay Garvey–Kelson 6-nuclide local stencil</span>
              </label>
            </details>

            <svg
              ref={attentionSvgRef}
              viewBox="0 0 360 326"
              role="img"
              aria-label={`3 by 3 local GATv2 attention weights centered on ${name} for ${model} ${attnLayer}`}
              style={{ width: '100%', maxWidth: '380px', marginInline: 'auto' }}
            >
              <title>{`3x3 GATv2 Attention around ${name} (${model}, ${attnLayer})`}</title>
              <defs>
                <marker id="drift-arrow" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                  <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="var(--neg-text)" />
                </marker>
              </defs>

              {/* Axes labels */}
              <text x="180" y="16" textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--text-muted)">
                Neutron number N → (N−1, N, N+1)
              </text>
              <text
                x="14"
                y="174"
                textAnchor="middle"
                fontSize="11"
                fontWeight="600"
                fill="var(--text-muted)"
                transform="rotate(-90 14 174)"
              >
                Proton number Z ↑
              </text>

              {/* Edges from neighbors to center */}
              {GRID_CELLS.filter((cell) => cell.kind !== 'self').map((cell) => {
                const w = weights9[cell.slot];
                if (w === null) return null;
                const col = cell.dn + 1;
                const row = 1 - cell.dz;
                const cx = 78 + col * 102;
                const cy = 66 + row * 94;
                const norm = w / maxNbrW;
                const strokeW = 1.2 + norm * 6.5;
                const opacity = 0.28 + norm * 0.68;
                return (
                  <line
                    key={`edge-${cell.slot}`}
                    x1={cx}
                    y1={cy}
                    x2={180}
                    y2={160}
                    stroke={cell.kind === 'diag' ? 'var(--pos-text)' : 'var(--accent)'}
                    strokeWidth={strokeW.toFixed(2)}
                    strokeOpacity={opacity.toFixed(2)}
                    strokeLinecap="round"
                  />
                );
              })}

              {/* 3x3 cells */}
              {GRID_CELLS.map((cell) => {
                const nz = selectedZ + cell.dz;
                const nn = selectedN + cell.dn;
                const w = weights9[cell.slot];
                const col = cell.dn + 1;
                const row = 1 - cell.dz;
                const x = 38 + col * 102;
                const y = 31 + row * 94;
                const boxW = 80;
                const boxH = 70;
                const existsInGlobal = byKey.has(nuclideKey(nz, nn));
                const present = w !== null;
                const isSelf = cell.kind === 'self';
                const inGk = showGkOverlay && GK_OFFSETS.has(`${cell.dz},${cell.dn}`);
                const fill = isSelf
                  ? 'var(--accent-soft)'
                  : present
                    ? 'var(--bg-surface)'
                    : 'var(--bg-subtle)';
                const stroke = inGk
                  ? 'var(--warn-text)'
                  : isSelf
                    ? 'var(--accent)'
                    : present
                      ? 'var(--border-strong)'
                      : 'var(--border-subtle)';

                return (
                  <g
                    key={`cell-${cell.slot}`}
                    onClick={() => {
                      if (!isSelf && existsInGlobal) onSelectNuclide(nz, nn);
                    }}
                    style={{ cursor: !isSelf && existsInGlobal ? 'pointer' : 'default' }}
                  >
                    <rect
                      x={x}
                      y={y}
                      width={boxW}
                      height={boxH}
                      rx={6}
                      fill={fill}
                      stroke={stroke}
                      strokeWidth={isSelf || inGk ? 2.2 : 1.1}
                      strokeDasharray={present ? undefined : '4 3'}
                    />
                    <text
                      x={x + boxW / 2}
                      y={y + 20}
                      textAnchor="middle"
                      fontSize="12"
                      fontWeight="700"
                      fill={present ? 'var(--text-primary)' : 'var(--text-muted)'}
                    >
                      {formatNuclideName(nz, nn)}
                    </text>
                    <text
                      x={x + boxW / 2}
                      y={y + 35}
                      textAnchor="middle"
                      fontSize="9.5"
                      fill="var(--text-muted)"
                    >
                      {isSelf ? 'Self-loop' : cell.kind === 'diag' ? 'Diag' : 'Axial'}
                    </text>
                    <text
                      x={x + boxW / 2}
                      y={y + 56}
                      textAnchor="middle"
                      fontSize="11.5"
                      fontWeight="700"
                      fill={present ? (cell.kind === 'diag' ? 'var(--pos-text)' : 'var(--accent)') : 'var(--text-muted)'}
                    >
                      {present ? `α = ${(w * 100).toFixed(1)}%` : 'Absent'}
                    </text>
                  </g>
                );
              })}

              {/* Drift vector anchored cleanly outside the center box */}
              {driftZVal !== null && driftNVal !== null && Math.hypot(driftZVal, driftNVal) > 0.01 && (() => {
                const dx = driftNVal;
                const dy = -driftZVal;
                const mag = Math.hypot(dx, dy);
                const scaleEdge = Math.min(
                  dx !== 0 ? 42 / Math.abs(dx) : Infinity,
                  dy !== 0 ? 37 / Math.abs(dy) : Infinity
                );
                const x1 = 180 + dx * scaleEdge;
                const y1 = 160 + dy * scaleEdge;
                const arrowLen = Math.min(48, mag * 90 + 14);
                const x2 = Math.max(28, Math.min(332, x1 + (dx / mag) * arrowLen));
                const y2 = Math.max(24, Math.min(298, y1 + (dy / mag) * arrowLen));
                return (
                  <g pointerEvents="none">
                    <circle cx={x1} cy={y1} r="2.6" fill="var(--neg-text)" />
                    <line
                      x1={x1}
                      y1={y1}
                      x2={x2}
                      y2={y2}
                      stroke="var(--neg-text)"
                      strokeWidth="2.4"
                      markerEnd="url(#drift-arrow)"
                    />
                  </g>
                );
              })()}

              {/* Compact legend inside SVG */}
              <text x="180" y="316" textAnchor="middle" fontSize="10" fill="var(--text-muted)">
                Solid lines: diagonal (blue) vs axial (teal) α · Red arrow: scaled attention drift vector
              </text>
            </svg>
          </>
        )}
      </div>

      {/* Derived physics observables */}
      <div className="section-block">
        <details className="flat-disclosure">
          <summary>Derived Nuclear Observables ({model}+NMGAT vs Exp: B/A, S_n, S_2n, Q_α, Q_β−)</summary>
          <div className="table-wrapper" tabIndex={0} role="region" aria-labelledby="derived-obs-cap">
            <table className="table-flat">
              <caption id="derived-obs-cap">
                Derived separation energies, decay Q values, and pairing/shell gaps for {name}
              </caption>
              <thead>
                <tr>
                  <th scope="col">Observable</th>
                  <th scope="col">{model}+NMGAT</th>
                  <th scope="col">Experiment</th>
                  <th scope="col">NMGAT − Exp</th>
                </tr>
              </thead>
              <tbody>
                {derived.map((row) => {
                  const diff =
                    row.pred !== null && row.exp !== null ? row.pred - row.exp : null;
                  return (
                    <tr key={row.label}>
                      <th scope="row">{row.label}</th>
                      <td>{fmtMeV(row.pred, 3)}</td>
                      <td>{fmtMeV(row.exp, 3)}</td>
                      <td>{fmtSignedMeV(diff, 3)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </details>
      </div>
    </div>
  );
};
