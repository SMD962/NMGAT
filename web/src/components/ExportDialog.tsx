import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  buildNuclidesCsv,
  buildNuclidesJson,
  downloadBlob,
  exportSvgAsPng,
  serializeSvgForExport,
} from '../lib/exporters';
import { nuclideKey, parseNuclideQuery } from '../lib/physics';
import { attachLightDismissFallback, closeDialogWithMotion } from '../lib/theme';
import type {
  ExportBackground,
  ManifestVersion,
  ModelKey,
  NuclidesDataset,
} from '../types/data';

interface ExportDialogProps {
  open: boolean;
  onClose: () => void;
  version: ManifestVersion;
  model: ModelKey;
  nuclides: NuclidesDataset;
  byKey: Map<number, number>;
  exportChartPng: (scale: 2 | 4, bg: ExportBackground) => void;
  exportChartSvg: (bg: ExportBackground) => string | null;
  getAttentionSvg: () => SVGSVGElement | null;
  getChainSvg: () => SVGSVGElement | null;
}

type SubsetScope = 'all' | 'train' | 'new23' | 'new147' | 'blind125' | 'd_ge_2' | 'custom_list';

export const ExportDialog: React.FC<ExportDialogProps> = ({
  open,
  onClose,
  version,
  model,
  nuclides,
  byKey,
  exportChartPng,
  exportChartSvg,
  getAttentionSvg,
  getChainSvg,
}) => {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [scope, setScope] = useState<SubsetScope>('new147');
  const [zMin, setZMin] = useState(8);
  const [zMax, setZMax] = useState(122);
  const [nMin, setNMin] = useState(8);
  const [nMax, setNMax] = useState(183);
  const [customList, setCustomList] = useState('100Sn, 101Sn, 104Y, 22Si, 28O, 132Sn, 208Pb');
  const [figTarget, setFigTarget] = useState<'chart' | 'attention' | 'chain'>('chart');
  const [figBg, setFigBg] = useState<ExportBackground>('paper');
  const [figScale, setFigScale] = useState<2 | 4>(2);
  const [figFeedback, setFigFeedback] = useState<string | null>(null);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      setFigFeedback(null);
      dialog.showModal();
    } else if (!open && dialog.open) {
      void closeDialogWithMotion(dialog);
    }
  }, [open]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleCancel = (e: Event) => {
      e.preventDefault();
      void closeDialogWithMotion(dialog).then(() => onClose());
    };
    const handleClose = () => {
      dialog.returnValue = '';
      onClose();
    };
    const detach = attachLightDismissFallback(dialog, () => {
      void closeDialogWithMotion(dialog).then(() => onClose());
    });

    dialog.addEventListener('cancel', handleCancel);
    dialog.addEventListener('close', handleClose);
    return () => {
      dialog.removeEventListener('cancel', handleCancel);
      dialog.removeEventListener('close', handleClose);
      detach();
    };
  }, [onClose]);

  const dismiss = () => {
    const dialog = dialogRef.current;
    if (dialog) {
      void closeDialogWithMotion(dialog).then(() => onClose());
    } else {
      onClose();
    }
  };

  const matchedIndices = useMemo(() => {
    const c = nuclides.columns;
    if (scope === 'custom_list') {
      const tokens = customList.split(/[\s,;\n]+/).filter(Boolean);
      const seen = new Set<number>();
      const out: number[] = [];
      for (const tok of tokens) {
        const p = parseNuclideQuery(tok);
        if (p?.z !== undefined && p?.n !== undefined) {
          const idx = byKey.get(nuclideKey(p.z, p.n));
          if (idx !== undefined && !seen.has(idx)) {
            seen.add(idx);
            out.push(idx);
          }
        }
      }
      return out;
    }

    const out: number[] = [];
    for (let i = 0; i < nuclides.count; i++) {
      const zi = c.z[i];
      const ni = c.n[i];
      if (zi < zMin || zi > zMax || ni < nMin || ni > nMax) continue;
      if (scope === 'train' && c.split[i] !== 'Train') continue;
      if (scope === 'new23' && c.split[i] !== 'Test') continue;
      if (scope === 'new147' && !c.new147[i]) continue;
      if (scope === 'blind125' && !c.blind125[i]) continue;
      if (scope === 'd_ge_2' && !(c.new147[i] && c.dMin[i] >= 2)) continue;
      out.push(i);
    }
    return out;
  }, [scope, zMin, zMax, nMin, nMax, customList, nuclides, byKey]);

  const handleDownloadData = (fmt: 'csv' | 'json') => {
    if (matchedIndices.length === 0) return;
    if (fmt === 'csv') {
      const csv = buildNuclidesCsv(nuclides, matchedIndices, version);
      downloadBlob(
        new Blob([csv], { type: 'text/csv;charset=utf-8' }),
        `nmgat_${version.id}_${scope}_${matchedIndices.length}.csv`
      );
    } else {
      const js = buildNuclidesJson(nuclides, matchedIndices, version);
      downloadBlob(
        new Blob([js], { type: 'application/json;charset=utf-8' }),
        `nmgat_${version.id}_${scope}_${matchedIndices.length}.json`
      );
    }
  };

  const handleFigureExport = async (fmt: 'png' | 'svg') => {
    setFigFeedback(null);
    if (figTarget === 'chart') {
      if (fmt === 'png') {
        exportChartPng(figScale, figBg);
      } else {
        const svgStr = exportChartSvg(figBg);
        if (svgStr) {
          downloadBlob(new Blob([svgStr], { type: 'image/svg+xml;charset=utf-8' }), `nmgat_${model}_chart.svg`);
        }
      }
      return;
    }

    const svgEl = figTarget === 'attention' ? getAttentionSvg() : getChainSvg();
    if (!svgEl) {
      setFigFeedback(
        figTarget === 'attention'
          ? 'Switch to the "Nuclide & Attention" tab (and select a small-graph nuclide) before exporting the 3×3 patch.'
          : 'Switch to the "Chains" tab (or open the Chain Dock) before exporting the chain plot.'
      );
      return;
    }
    const baseName = figTarget === 'attention' ? `nmgat_${model}_attention_3x3` : `nmgat_${model}_chain`;
    if (fmt === 'svg') {
      const svgStr = serializeSvgForExport(svgEl, figBg);
      downloadBlob(new Blob([svgStr], { type: 'image/svg+xml;charset=utf-8' }), `${baseName}.svg`);
    } else {
      await exportSvgAsPng(svgEl, `${baseName}_${figScale}x.png`, figScale, figBg);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      className="app-dialog"
      closedby="any"
      aria-labelledby="export-dialog-title"
    >
      <div className="dialog-head">
        <h1 id="export-dialog-title">Custom Query &amp; Publication Export</h1>
        <button type="button" className="btn btn-sm" onClick={dismiss} aria-label="Close dialog">
          Close
        </button>
      </div>

      <div className="dialog-body">
        <div className="section-card">
          <h2 className="section-title" style={{ marginBottom: '0.55rem' }}>
            1. Tabular Data Export (CSV / JSON)
          </h2>
          <div className="form-grid-2" style={{ marginBottom: '0.65rem' }}>
            <div className="filter-field">
              <label className="ctrl-label" htmlFor="exp-scope">Nuclide Subset</label>
              <select
                id="exp-scope"
                className="select-ctrl"
                value={scope}
                onChange={(e) => setScope(e.target.value as SubsetScope)}
              >
                <option value="new147">AME2026 New 147</option>
                <option value="blind125">AME2026 Purely Blind 125</option>
                <option value="d_ge_2">AME2026 2-Step Extrap. (d=2, 11)</option>
                <option value="new23">Post-AME2020 NEW23 (23)</option>
                <option value="train">AME2020 TrainA (2,456)</option>
                <option value="all">Full Global Table (7,775)</option>
                <option value="custom_list">Custom Nuclide List</option>
              </select>
            </div>

            {scope !== 'custom_list' && (
              <div className="form-grid-2">
                <div className="filter-field">
                  <label className="ctrl-label" htmlFor="exp-zmin">Z min / max</label>
                  <div style={{ display: 'flex', gap: '0.3rem' }}>
                    <input
                      id="exp-zmin"
                      type="number"
                      className="input-ctrl num"
                      style={{ width: '50%' }}
                      value={zMin}
                      onChange={(e) => setZMin(Number(e.target.value) || 8)}
                    />
                    <input
                      aria-label="Z max"
                      type="number"
                      className="input-ctrl num"
                      style={{ width: '50%' }}
                      value={zMax}
                      onChange={(e) => setZMax(Number(e.target.value) || 122)}
                    />
                  </div>
                </div>
                <div className="filter-field">
                  <label className="ctrl-label" htmlFor="exp-nmin">N min / max</label>
                  <div style={{ display: 'flex', gap: '0.3rem' }}>
                    <input
                      id="exp-nmin"
                      type="number"
                      className="input-ctrl num"
                      style={{ width: '50%' }}
                      value={nMin}
                      onChange={(e) => setNMin(Number(e.target.value) || 8)}
                    />
                    <input
                      aria-label="N max"
                      type="number"
                      className="input-ctrl num"
                      style={{ width: '50%' }}
                      value={nMax}
                      onChange={(e) => setNMax(Number(e.target.value) || 183)}
                    />
                  </div>
                </div>
              </div>
            )}
          </div>

          {scope === 'custom_list' && (
            <div className="filter-field">
              <label className="ctrl-label" htmlFor="exp-custom-list">
                Paste nuclides (comma/space separated, e.g. 100Sn, 104Y, 208Pb)
              </label>
              <textarea
                id="exp-custom-list"
                className="textarea-ctrl mono"
                rows={2}
                value={customList}
                onChange={(e) => setCustomList(e.target.value)}
              />
            </div>
          )}

          <div className="filter-row">
            <span className="num">
              Matched: <strong>{matchedIndices.length}</strong> nuclides (includes WS4, DZ, LDM + Ensemble SD + AME2020/2026)
            </span>
            <div style={{ display: 'flex', gap: '0.4rem' }}>
              <button
                type="button"
                className="btn btn-sm btn-primary"
                disabled={matchedIndices.length === 0}
                onClick={() => handleDownloadData('csv')}
              >
                Download CSV
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={matchedIndices.length === 0}
                onClick={() => handleDownloadData('json')}
              >
                Download JSON
              </button>
            </div>
          </div>
        </div>

        <div className="section-card">
          <h2 className="section-title" style={{ marginBottom: '0.55rem' }}>
            2. Publication Figure Export (PNG / Vector SVG)
          </h2>
          <div className="form-grid-2" style={{ marginBottom: '0.65rem' }}>
            <div className="filter-field">
              <label className="ctrl-label" htmlFor="exp-fig-target">Figure Source</label>
              <select
                id="exp-fig-target"
                className="select-ctrl"
                value={figTarget}
                onChange={(e) => setFigTarget(e.target.value as 'chart' | 'attention' | 'chain')}
              >
                <option value="chart">Main 2D Nuclide Chart</option>
                <option value="attention">3×3 Local Graph Attention Patch</option>
                <option value="chain">Chain Comparison Plot</option>
              </select>
            </div>

            <div className="filter-field">
              <label className="ctrl-label" htmlFor="exp-fig-bg">Export Background</label>
              <select
                id="exp-fig-bg"
                className="select-ctrl"
                value={figBg}
                onChange={(e) => setFigBg(e.target.value as ExportBackground)}
              >
                <option value="paper">Paper White (#FFFFFF, publication-ready)</option>
                <option value="transparent">Transparent</option>
                <option value="theme">Match Current UI Theme</option>
              </select>
            </div>
          </div>

          <div className="filter-row">
            <div className="ctrl-group">
              <span className="ctrl-label">PNG Resolution</span>
              <div className="segmented" role="group" aria-label="PNG export scale">
                <button type="button" aria-pressed={figScale === 2} onClick={() => setFigScale(2)}>
                  2× High-DPI
                </button>
                <button type="button" aria-pressed={figScale === 4} onClick={() => setFigScale(4)}>
                  4× Print
                </button>
              </div>
            </div>
            <div style={{ display: 'flex', gap: '0.4rem' }}>
              <button type="button" className="btn btn-sm btn-primary" onClick={() => void handleFigureExport('png')}>
                Export PNG
              </button>
              <button type="button" className="btn btn-sm" onClick={() => void handleFigureExport('svg')}>
                Export SVG
              </button>
            </div>
          </div>

          {figFeedback && (
            <div className="notice-box warn" style={{ marginTop: '0.6rem', marginBottom: 0 }}>
              {figFeedback}
            </div>
          )}
        </div>
      </div>

      <div className="dialog-foot">
        <button type="button" className="btn" onClick={dismiss}>
          Close
        </button>
      </div>
    </dialog>
  );
};
