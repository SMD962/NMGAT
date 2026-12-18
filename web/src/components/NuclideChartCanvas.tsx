import React, {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from 'react';
import { buildColormapRgbLut, cssLinearGradient, sampleColormap } from '../lib/colormaps';
import { downloadBlob, resolveExportPalette } from '../lib/exporters';
import { getLayerColormap, getLayerSpec, normalizeValueToT } from '../lib/layers';
import { fmtMeV, fmtSignedMeV, formatNuclideName, nuclideKey } from '../lib/physics';
import type { RenderedTheme } from '../lib/theme';
import type {
  ChartFilterState,
  ColorLayerKey,
  ExportBackground,
  ManifestData,
  ModelKey,
  NuclidesDataset,
} from '../types/data';

export interface NuclideChartHandle {
  zoomToNuclide: (z: number, n: number) => void;
  resetView: () => void;
  fitAme2026: () => void;
  exportPng: (scale: 2 | 4, bg: ExportBackground) => void;
  exportSvg: (bg: ExportBackground) => string;
}

interface NuclideChartCanvasProps {
  nuclides: NuclidesDataset;
  manifest: ManifestData;
  byKey: Map<number, number>;
  model: ModelKey;
  layer: ColorLayerKey;
  values: (number | null)[];
  bareResValues: (number | null)[];
  nmgatResValues: (number | null)[];
  filters: ChartFilterState;
  selectedZ: number;
  selectedN: number;
  swipeEnabled: boolean;
  theme: RenderedTheme;
  onSelectNuclide: (z: number, n: number) => void;
  onClearHighlight: () => void;
  showGuide: boolean;
  onDismissGuide: () => void;
  onSelectPreset: (preset: 'ldm_swipe' | 'ame26_blind' | 'sn100_attn') => void;
}

function isNuclideHighlighted(
  c: NuclidesDataset['columns'],
  i: number,
  hl: ChartFilterState['highlightAme2026']
): boolean {
  if (hl === 'all_147') return c.new147[i];
  if (hl === 'blind_125') return c.blind125[i];
  if (hl === 'd_ge_2') return c.new147[i] && c.dMin[i] >= 2;
  if (hl === 'revised_6') return c.split[i] === 'Test' && c.rev[i] !== null && Math.abs(c.rev[i]!) > 0.05;
  return false;
}

interface Viewport {
  cx: number; // N center
  cy: number; // Z center
  cellPx: number;
}

const DEFAULT_N_MID = 95.5;
const DEFAULT_Z_MID = 65;

export const NuclideChartCanvas = forwardRef<NuclideChartHandle, NuclideChartCanvasProps>(
  (
    {
      nuclides,
      manifest,
      byKey,
      model,
      layer,
      values,
      bareResValues,
      nmgatResValues,
      filters,
      selectedZ,
      selectedN,
      swipeEnabled,
      theme,
      onSelectNuclide,
      onClearHighlight,
      showGuide,
      onDismissGuide,
      onSelectPreset,
    },
    ref
  ) => {
    const stageRef = useRef<HTMLDivElement>(null);
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const [size, setSize] = useState({ w: 800, h: 520 });
    const [view, setView] = useState<Viewport>({ cx: DEFAULT_N_MID, cy: DEFAULT_Z_MID, cellPx: 4.5 });
    const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
    const [swipeRatio, setSwipeRatio] = useState(0.5);
    const [touchPanLocked, setTouchPanLocked] = useState(false);
    const hasAutoFit = useRef(false);
    const sizeRef = useRef(size);
    sizeRef.current = size;

    useEffect(() => {
      if (swipeEnabled) {
        setSwipeRatio(0.5);
      }
    }, [swipeEnabled]);

    const spec = useMemo(() => getLayerSpec(layer), [layer]);
    const activeColormap = useMemo(
      () => (swipeEnabled ? 'rdbu' : getLayerColormap(spec, filters.sequentialPalette)),
      [swipeEnabled, spec, filters.sequentialPalette]
    );
    const activeRange = useMemo<[number, number]>(() => {
      if (swipeEnabled) {
        return model === 'LDM' ? [-1.8, 1.8] : [-1.0, 1.0];
      }
      return spec.defaultRange;
    }, [swipeEnabled, model, spec]);

    const lut = useMemo(() => buildColormapRgbLut(activeColormap, 256), [activeColormap]);
    const swipeBareSpec = useMemo(() => getLayerSpec('bare_res_26'), []);
    const activeNormSpec = swipeEnabled ? swipeBareSpec : spec;

    const computeFitView = useCallback((w: number, h: number, n0 = 8, n1 = 183, z0 = 8, z1 = 122): Viewport => {
      const leftPad = Math.max(46, Math.round(w * 0.06));
      const rightPad = Math.max(24, Math.round(w * 0.04));
      const topPad = 48;
      const bottomPad = 28;
      const availW = Math.max(120, w - leftPad - rightPad);
      const availH = Math.max(120, h - topPad - bottomPad);
      const spanN = Math.max(1, n1 - n0 + 1);
      const spanZ = Math.max(1, z1 - z0 + 1);
      const cellPx = Math.max(1.2, Math.min(availW / spanN, availH / spanZ));
      const targetScreenCx = leftPad + availW / 2;
      const targetScreenCy = topPad + availH / 2;
      const nMid = (n0 + n1) / 2;
      const zMid = (z0 + z1) / 2;
      return {
        cx: nMid - (targetScreenCx - w / 2) / cellPx,
        cy: zMid + (targetScreenCy - h / 2) / cellPx,
        cellPx,
      };
    }, []);

    useEffect(() => {
      const el = stageRef.current;
      if (!el) return;
      const ro = new ResizeObserver((entries) => {
        for (const entry of entries) {
          const w = Math.max(240, Math.floor(entry.contentRect.width));
          const h = Math.max(240, Math.floor(entry.contentRect.height));
          setSize({ w, h });
          if (!hasAutoFit.current) {
            hasAutoFit.current = true;
            setView(computeFitView(w, h));
          }
        }
      });
      ro.observe(el);
      return () => ro.disconnect();
    }, [computeFitView]);

    const worldToScreen = useCallback(
      (n: number, z: number, v: Viewport, w: number, h: number) => {
        const x = w / 2 + (n - v.cx) * v.cellPx;
        const y = h / 2 - (z - v.cy) * v.cellPx;
        return { x, y };
      },
      []
    );

    const screenToWorld = useCallback(
      (sx: number, sy: number, v: Viewport, w: number, h: number) => {
        const n = Math.round(v.cx + (sx - w / 2) / v.cellPx);
        const z = Math.round(v.cy - (sy - h / 2) / v.cellPx);
        return { n, z };
      },
      []
    );

    const drawScene = useCallback(
      (
        ctx: CanvasRenderingContext2D,
        w: number,
        h: number,
        v: Viewport,
        pal: ReturnType<typeof resolveExportPalette>,
        isTransparent: boolean
      ) => {
        if (isTransparent) {
          ctx.clearRect(0, 0, w, h);
        } else {
          ctx.fillStyle = pal.chartBg;
          ctx.fillRect(0, 0, w, h);
        }

        const c = nuclides.columns;
        const half = v.cellPx * 0.5;
        const gap = v.cellPx >= 10 ? 0.8 : v.cellPx >= 5 ? 0.35 : 0;
        const boxSize = Math.max(1, v.cellPx - gap);

        // Magic number lines
        if (filters.showMagicLines) {
          ctx.save();
          ctx.strokeStyle = pal.grid;
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 3]);
          for (const mz of manifest.constants.magicZ) {
            const { y } = worldToScreen(0, mz, v, w, h);
            if (y >= 0 && y <= h) {
              ctx.beginPath();
              ctx.moveTo(0, y);
              ctx.lineTo(w, y);
              ctx.stroke();
            }
          }
          for (const mn of manifest.constants.magicN) {
            const { x } = worldToScreen(mn, 0, v, w, h);
            if (x >= 0 && x <= w) {
              ctx.beginPath();
              ctx.moveTo(x, 0);
              ctx.lineTo(x, h);
              ctx.stroke();
            }
          }
          ctx.restore();
        }

        // N = Z line
        if (filters.showNequalsZ) {
          ctx.save();
          ctx.strokeStyle = pal.border;
          ctx.lineWidth = 1;
          ctx.setLineDash([5, 4]);
          const p1 = worldToScreen(8, 8, v, w, h);
          const p2 = worldToScreen(122, 122, v, w, h);
          ctx.beginPath();
          ctx.moveTo(p1.x, p1.y);
          ctx.lineTo(p2.x, p2.y);
          ctx.stroke();
          ctx.restore();
        }

        const swipeX = Math.round(w * swipeRatio);
        const hlMode = filters.highlightAme2026;
        const hasHl = hlMode !== 'none';

        const drawSingleCell = (
          i: number,
          val: number | null,
          isHlCell: boolean,
          sx: number,
          sy: number
        ) => {
          const zi = c.z[i];
          const ni = c.n[i];
          const entry =
            val === null || !Number.isFinite(val)
              ? null
              : lut[Math.min(255, Math.max(0, Math.round(normalizeValueToT(val, activeNormSpec, activeRange) * 255)))];
          ctx.fillStyle = entry ? entry.css : pal.unmeasured;
          ctx.fillRect(sx, sy, boxSize, boxSize);

          if (isHlCell) {
            const outset = v.cellPx < 10 ? 0.5 : 0;
            const ringColor = c.dMin[i] >= 2 ? pal.hlD2 : pal.hlPrimary;
            ctx.strokeStyle = pal.hlHalo;
            ctx.lineWidth = v.cellPx < 10 ? 2.6 : 3.2;
            ctx.strokeRect(
              sx - outset,
              sy - outset,
              Math.max(1, boxSize + outset * 2),
              Math.max(1, boxSize + outset * 2)
            );
            ctx.strokeStyle = ringColor;
            ctx.lineWidth = v.cellPx < 10 ? 1.5 : 2.1;
            ctx.strokeRect(
              sx - outset,
              sy - outset,
              Math.max(1, boxSize + outset * 2),
              Math.max(1, boxSize + outset * 2)
            );
          }

          // LOD labels when zoomed in with adaptive ink contrast
          if (v.cellPx >= 28) {
            ctx.fillStyle = entry ? entry.textInk : pal.ink;
            const fontSize = Math.min(11, Math.max(8, Math.floor(v.cellPx * 0.27)));
            ctx.font = `600 ${fontSize}px system-ui, sans-serif`;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(formatNuclideName(zi, ni, c.el[i]), sx + boxSize / 2, sy + boxSize * 0.36);
            if (val !== null && Number.isFinite(val)) {
              ctx.font = `500 ${Math.max(7.5, fontSize - 1)}px ui-monospace, monospace`;
              ctx.fillText(val.toFixed(2), sx + boxSize / 2, sy + boxSize * 0.72);
            }
          }
        };

        const drawCellsPass = (valArr: (number | null)[], clipLeft?: number, clipRight?: number) => {
          ctx.save();
          if (clipLeft !== undefined && clipRight !== undefined) {
            ctx.beginPath();
            ctx.rect(clipLeft, 0, Math.max(0, clipRight - clipLeft), h);
            ctx.clip();
          }

          if (hasHl) {
            ctx.globalAlpha = 0.22;
          }
          for (let i = 0; i < nuclides.count; i++) {
            const zi = c.z[i];
            const ni = c.n[i];
            if (zi < filters.zMin || zi > filters.zMax || ni < filters.nMin || ni > filters.nMax) continue;
            if (filters.splitFilter !== 'all' && c.split[i] !== filters.splitFilter) continue;
            if (hasHl && isNuclideHighlighted(c, i, hlMode)) continue;

            const sx = w / 2 + (ni - v.cx) * v.cellPx - half + gap / 2;
            const sy = h / 2 - (zi - v.cy) * v.cellPx - half + gap / 2;
            if (sx + boxSize < 0 || sx > w || sy + boxSize < 0 || sy > h) continue;
            drawSingleCell(i, valArr[i], false, sx, sy);
          }

          if (hasHl) {
            ctx.globalAlpha = 1;
            for (let i = 0; i < nuclides.count; i++) {
              const zi = c.z[i];
              const ni = c.n[i];
              if (zi < filters.zMin || zi > filters.zMax || ni < filters.nMin || ni > filters.nMax) continue;
              if (filters.splitFilter !== 'all' && c.split[i] !== filters.splitFilter) continue;
              if (!isNuclideHighlighted(c, i, hlMode)) continue;

              const sx = w / 2 + (ni - v.cx) * v.cellPx - half + gap / 2;
              const sy = h / 2 - (zi - v.cy) * v.cellPx - half + gap / 2;
              if (sx + boxSize < 0 || sx > w || sy + boxSize < 0 || sy > h) continue;
              drawSingleCell(i, valArr[i], true, sx, sy);
            }
          }

          ctx.restore();
        };

        if (swipeEnabled) {
          drawCellsPass(bareResValues, 0, swipeX);
          drawCellsPass(nmgatResValues, swipeX, w);
        } else {
          drawCellsPass(values);
        }

        // Hover cell outline
        const selIdx = byKey.get(nuclideKey(selectedZ, selectedN));
        if (hoveredIdx !== null && hoveredIdx !== selIdx) {
          const { x, y } = worldToScreen(c.n[hoveredIdx], c.z[hoveredIdx], v, w, h);
          const pad = Math.max(v.cellPx, 6);
          ctx.save();
          ctx.strokeStyle = pal.ink;
          ctx.lineWidth = 1.5;
          ctx.strokeRect(x - pad / 2 - 0.5, y - pad / 2 - 0.5, pad + 1, pad + 1);
          ctx.restore();
        }

        // Selected nuclide reticle
        if (selIdx !== undefined) {
          const { x, y } = worldToScreen(selectedN, selectedZ, v, w, h);
          const pad = Math.max(v.cellPx, 8);
          ctx.save();
          ctx.strokeStyle = pal.hlHalo;
          ctx.lineWidth = 2.6;
          ctx.strokeRect(x - pad / 2 - 1, y - pad / 2 - 1, pad + 2, pad + 2);
          ctx.strokeStyle = pal.accent;
          ctx.lineWidth = 1.8;
          ctx.strokeRect(x - pad / 2 - 3, y - pad / 2 - 3, pad + 6, pad + 6);
          ctx.restore();
        }

        // Subtle axis ticks along bottom & left edges
        ctx.save();
        ctx.font = '600 11px ui-monospace, monospace';
        ctx.fillStyle = pal.muted;
        const step = v.cellPx >= 14 ? 5 : v.cellPx >= 7 ? 10 : 20;
        const nStart = Math.max(0, Math.floor((v.cx - w / (2 * v.cellPx)) / step) * step);
        const nEnd = Math.min(200, Math.ceil((v.cx + w / (2 * v.cellPx)) / step) * step);
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        for (let nn = nStart; nn <= nEnd; nn += step) {
          if (nn < 8) continue;
          const { x } = worldToScreen(nn, 0, v, w, h);
          if (x > 26 && x < w - 16) {
            ctx.fillText(`N=${nn}`, x, h - 4);
          }
        }
        const zStart = Math.max(0, Math.floor((v.cy - h / (2 * v.cellPx)) / step) * step);
        const zEnd = Math.min(130, Math.ceil((v.cy + h / (2 * v.cellPx)) / step) * step);
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        for (let zz = zStart; zz <= zEnd; zz += step) {
          if (zz < 8) continue;
          const { y } = worldToScreen(0, zz, v, w, h);
          if (y > 44 && y < h - 22) {
            ctx.fillText(`Z=${zz}`, 6, y);
          }
        }
        ctx.restore();
      },
      [
        nuclides,
        filters,
        manifest.constants,
        swipeRatio,
        swipeEnabled,
        bareResValues,
        nmgatResValues,
        values,
        activeNormSpec,
        activeRange,
        lut,
        byKey,
        selectedZ,
        selectedN,
        hoveredIdx,
        worldToScreen,
      ]
    );

    useEffect(() => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.floor(size.w * dpr);
      canvas.height = Math.floor(size.h * dpr);
      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const pal = resolveExportPalette('theme', theme);
      drawScene(ctx, size.w, size.h, view, pal, false);
    }, [size, view, drawScene, theme]);

    useImperativeHandle(
      ref,
      () => ({
        zoomToNuclide(z: number, n: number) {
          setView((prev) => ({
            cx: n,
            cy: z,
            cellPx: Math.max(prev.cellPx, 24),
          }));
        },
        resetView() {
          setView(computeFitView(size.w, size.h));
        },
        fitAme2026() {
          setView(computeFitView(size.w, size.h, 8, 172, 8, 110));
        },
        exportPng(scale: 2 | 4, bg: ExportBackground) {
          const outW = size.w * scale;
          const outH = size.h * scale;
          const off = document.createElement('canvas');
          off.width = outW;
          off.height = outH;
          const ctx = off.getContext('2d');
          if (!ctx) return;
          ctx.setTransform(scale, 0, 0, scale, 0, 0);
          const pal = resolveExportPalette(bg, theme);
          drawScene(ctx, size.w, size.h, view, pal, bg === 'transparent');

          if (swipeEnabled) {
            const sx = Math.round(size.w * swipeRatio);
            ctx.strokeStyle = pal.accent;
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(sx, 0);
            ctx.lineTo(sx, size.h);
            ctx.stroke();
          }

          off.toBlob((blob) => {
            if (blob) downloadBlob(blob, `nmgat_${model}_${swipeEnabled ? 'swipe' : layer}_${scale}x.png`);
          }, 'image/png');
        },
        exportSvg(bg: ExportBackground) {
          const pal = resolveExportPalette(bg, theme);
          const c = nuclides.columns;
          const gap = view.cellPx >= 10 ? 0.8 : view.cellPx >= 5 ? 0.35 : 0;
          const boxSize = Math.max(1, view.cellPx - gap);
          const half = view.cellPx * 0.5;
          const baseRects: string[] = [];
          const hlRects: string[] = [];
          const valSource = swipeEnabled ? nmgatResValues : values;
          const hlMode = filters.highlightAme2026;
          const hasHl = hlMode !== 'none';
          for (let i = 0; i < nuclides.count; i++) {
            const zi = c.z[i];
            const ni = c.n[i];
            if (zi < filters.zMin || zi > filters.zMax || ni < filters.nMin || ni > filters.nMax) continue;
            if (filters.splitFilter !== 'all' && c.split[i] !== filters.splitFilter) continue;
            const sx = size.w / 2 + (ni - view.cx) * view.cellPx - half + gap / 2;
            const sy = size.h / 2 - (zi - view.cy) * view.cellPx - half + gap / 2;
            if (sx + boxSize < 0 || sx > size.w || sy + boxSize < 0 || sy > size.h) continue;
            const val = swipeEnabled && sx + boxSize / 2 < size.w * swipeRatio ? bareResValues[i] : valSource[i];
            const fill =
              val === null || !Number.isFinite(val)
                ? pal.unmeasured
                : sampleColormap(activeColormap, normalizeValueToT(val, activeNormSpec, activeRange));
            const hl = hasHl && isNuclideHighlighted(c, i, hlMode);
            if (hl) {
              const ringColor = c.dMin[i] >= 2 ? pal.hlD2 : pal.hlPrimary;
              hlRects.push(
                `<rect x="${sx.toFixed(2)}" y="${sy.toFixed(2)}" width="${boxSize.toFixed(2)}" height="${boxSize.toFixed(2)}" fill="${fill}" stroke="${ringColor}" stroke-width="1.4" />`
              );
            } else {
              const op = hasHl ? ' fill-opacity="0.22"' : '';
              baseRects.push(
                `<rect x="${sx.toFixed(2)}" y="${sy.toFixed(2)}" width="${boxSize.toFixed(2)}" height="${boxSize.toFixed(2)}" fill="${fill}"${op} />`
              );
            }
          }
          const bgRect = pal.bg ? `<rect x="0" y="0" width="${size.w}" height="${size.h}" fill="${pal.bg}" />` : '';
          return `<?xml version="1.0" encoding="UTF-8"?>\n<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${size.w} ${size.h}" width="${size.w}" height="${size.h}">${bgRect}${baseRects.join('')}${hlRects.join('')}</svg>`;
        },
      }),
      [
        computeFitView,
        size,
        view,
        drawScene,
        swipeEnabled,
        swipeRatio,
        model,
        layer,
        theme,
        nuclides,
        filters,
        nmgatResValues,
        bareResValues,
        values,
        activeColormap,
        activeNormSpec,
        activeRange,
      ]
    );

    // Pointer panning, touch pinch-zoom & click selection
    const dragRef = useRef<{ active: boolean; sx: number; sy: number; cx: number; cy: number; moved: boolean }>({
      active: false,
      sx: 0,
      sy: 0,
      cx: 0,
      cy: 0,
      moved: false,
    });
    const touchPointsRef = useRef<Map<number, { x: number; y: number }>>(new Map());
    const pinchRef = useRef<{
      dist: number;
      midX: number;
      midY: number;
      cx: number;
      cy: number;
      cellPx: number;
    } | null>(null);

    const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (e.pointerType !== 'touch') {
        if (e.button !== 0) return;
        e.currentTarget.setPointerCapture(e.pointerId);
        dragRef.current = {
          active: true,
          sx: e.clientX,
          sy: e.clientY,
          cx: view.cx,
          cy: view.cy,
          moved: false,
        };
        return;
      }

      touchPointsRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (touchPointsRef.current.size === 2) {
        const pts = Array.from(touchPointsRef.current.values());
        const rect = e.currentTarget.getBoundingClientRect();
        const dist = Math.max(1, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
        const midX = (pts[0].x + pts[1].x) / 2 - rect.left;
        const midY = (pts[0].y + pts[1].y) / 2 - rect.top;
        pinchRef.current = { dist, midX, midY, cx: view.cx, cy: view.cy, cellPx: view.cellPx };
        dragRef.current.moved = true;
        return;
      }

      if (touchPointsRef.current.size === 1) {
        if (touchPanLocked) {
          e.currentTarget.setPointerCapture(e.pointerId);
        }
        pinchRef.current = null;
        dragRef.current = {
          active: true,
          sx: e.clientX,
          sy: e.clientY,
          cx: view.cx,
          cy: view.cy,
          moved: false,
        };
      }
    };

    const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
      const rect = e.currentTarget.getBoundingClientRect();
      const lx = e.clientX - rect.left;
      const ly = e.clientY - rect.top;

      if (e.pointerType === 'touch') {
        if (!touchPointsRef.current.has(e.pointerId)) return;
        touchPointsRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

        if (touchPointsRef.current.size >= 2 && pinchRef.current) {
          const pts = Array.from(touchPointsRef.current.values());
          const dist = Math.max(1, Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y));
          const midX = (pts[0].x + pts[1].x) / 2 - rect.left;
          const midY = (pts[0].y + pts[1].y) / 2 - rect.top;
          const p = pinchRef.current;
          const nextCell = Math.max(1.2, Math.min(64, p.cellPx * (dist / p.dist)));
          const worldN = p.cx + (p.midX - size.w / 2) / p.cellPx;
          const worldZ = p.cy - (p.midY - size.h / 2) / p.cellPx;
          dragRef.current.moved = true;
          setView({
            cellPx: nextCell,
            cx: worldN - (midX - size.w / 2) / nextCell,
            cy: worldZ + (midY - size.h / 2) / nextCell,
          });
          return;
        }

        if (touchPointsRef.current.size === 1 && dragRef.current.active) {
          const dx = e.clientX - dragRef.current.sx;
          const dy = e.clientY - dragRef.current.sy;
          if (Math.hypot(dx, dy) > 8) dragRef.current.moved = true;
          if (touchPanLocked) {
            setView((prev) => ({
              ...prev,
              cx: dragRef.current.cx - dx / prev.cellPx,
              cy: dragRef.current.cy + dy / prev.cellPx,
            }));
          }
        }
        return;
      }

      if (dragRef.current.active) {
        const dx = e.clientX - dragRef.current.sx;
        const dy = e.clientY - dragRef.current.sy;
        if (Math.hypot(dx, dy) > 3) dragRef.current.moved = true;
        setView((prev) => ({
          ...prev,
          cx: dragRef.current.cx - dx / prev.cellPx,
          cy: dragRef.current.cy + dy / prev.cellPx,
        }));
        return;
      }

      const { n, z } = screenToWorld(lx, ly, view, size.w, size.h);
      const idx = byKey.get(nuclideKey(z, n));
      setHoveredIdx(idx ?? null);
    };

    const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (e.pointerType === 'touch') {
        touchPointsRef.current.delete(e.pointerId);
        if (touchPointsRef.current.size < 2) {
          pinchRef.current = null;
        }
        if (touchPointsRef.current.size > 0) return;
        const wasActive = dragRef.current.active;
        const wasMoved = dragRef.current.moved;
        dragRef.current.active = false;
        if (wasActive && !wasMoved) {
          const rect = e.currentTarget.getBoundingClientRect();
          const { n, z } = screenToWorld(e.clientX - rect.left, e.clientY - rect.top, view, size.w, size.h);
          const idx = byKey.get(nuclideKey(z, n));
          if (idx !== undefined) onSelectNuclide(z, n);
        }
        return;
      }

      if (!dragRef.current.active) return;
      const wasMoved = dragRef.current.moved;
      dragRef.current.active = false;
      if (!wasMoved) {
        const rect = e.currentTarget.getBoundingClientRect();
        const { n, z } = screenToWorld(e.clientX - rect.left, e.clientY - rect.top, view, size.w, size.h);
        const idx = byKey.get(nuclideKey(z, n));
        if (idx !== undefined) onSelectNuclide(z, n);
      }
    };

    const handlePointerCancel = (e: React.PointerEvent<HTMLCanvasElement>) => {
      touchPointsRef.current.delete(e.pointerId);
      if (touchPointsRef.current.size < 2) {
        pinchRef.current = null;
      }
      if (e.pointerType !== 'touch' || touchPointsRef.current.size === 0) {
        dragRef.current.active = false;
      }
    };

    // Non-passive wheel zoom anchored to pointer cursor
    useEffect(() => {
      const el = canvasRef.current;
      if (!el) return;
      const onWheel = (e: WheelEvent) => {
        e.preventDefault();
        const rect = el.getBoundingClientRect();
        const lx = e.clientX - rect.left;
        const ly = e.clientY - rect.top;
        const { w: cw, h: ch } = sizeRef.current;
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        setView((prev) => {
          const nextCell = Math.max(1.2, Math.min(64, prev.cellPx * factor));
          const worldN = prev.cx + (lx - cw / 2) / prev.cellPx;
          const worldZ = prev.cy - (ly - ch / 2) / prev.cellPx;
          return {
            cellPx: nextCell,
            cx: worldN - (lx - cw / 2) / nextCell,
            cy: worldZ + (ly - ch / 2) / nextCell,
          };
        });
      };
      el.addEventListener('wheel', onWheel, { passive: false });
      return () => el.removeEventListener('wheel', onWheel);
    }, []);

    // Swipe divider dragging
    const swipeDragRef = useRef(false);
    const handleSwipeMove = (e: React.PointerEvent<HTMLButtonElement>) => {
      if (!swipeDragRef.current || !stageRef.current) return;
      const rect = stageRef.current.getBoundingClientRect();
      const ratio = (e.clientX - rect.left) / rect.width;
      setSwipeRatio(Math.max(0, Math.min(1, ratio)));
    };

    const hoveredInfo = useMemo(() => {
      if (hoveredIdx === null) return null;
      const c = nuclides.columns;
      const zi = c.z[hoveredIdx];
      const ni = c.n[hoveredIdx];
      const name = formatNuclideName(zi, ni, c.el[hoveredIdx]);
      const val = swipeEnabled ? nmgatResValues[hoveredIdx] : values[hoveredIdx];
      const bare = bareResValues[hoveredIdx];
      const sd = nuclides.models[model].sd[hoveredIdx];
      return { zi, ni, name, split: c.split[hoveredIdx], val, bare, sd, in147: c.new147[hoveredIdx] };
    }, [hoveredIdx, nuclides, swipeEnabled, nmgatResValues, values, bareResValues, model]);

    const hlStats = useMemo(() => {
      const hl = filters.highlightAme2026;
      if (hl === 'none') return null;
      const c = nuclides.columns;
      let total = 0;
      let d2 = 0;
      for (let i = 0; i < nuclides.count; i++) {
        if (!isNuclideHighlighted(c, i, hl)) continue;
        total++;
        if (c.dMin[i] >= 2) d2++;
      }
      const label =
        hl === 'all_147'
          ? 'AME2026 New'
          : hl === 'blind_125'
          ? 'Blind Test'
          : hl === 'd_ge_2'
          ? 'Two-step d=2'
          : 'Revised NEW23 (>50 keV)';
      return {
        total,
        d2,
        label,
        isD2Only: hl === 'd_ge_2',
        showD2Swatch: hl === 'all_147' || hl === 'blind_125',
      };
    }, [filters.highlightAme2026, nuclides]);

    const fmtLegendTick = (val: number) => {
      const rounded = Math.abs(val) < 1 && val !== 0 ? val.toFixed(2) : val % 1 !== 0 ? val.toFixed(1) : String(val);
      return activeNormSpec.centerValue === 0 && val > 0 ? `+${rounded}` : rounded;
    };

    const hlPal = resolveExportPalette('theme', theme);
    const knobOffsetPx = swipeRatio < 0.03 ? 12 : swipeRatio > 0.97 ? -12 : 0;

    return (
      <section className="chart-pane" aria-label="Interactive Nuclide Chart">
        {showGuide && (
          <div className="guide-strip" role="region" aria-label="Quick start guide">
            <div className="guide-strip-main">
              <span className="guide-strip-text">
                <strong>Quick start:</strong> Each square is a nucleus (Z, N). Click any cell or try:
              </span>
              <div className="guide-chips">
                <button type="button" className="guide-chip" onClick={() => onSelectPreset('ldm_swipe')}>
                  Before / After (LDM)
                </button>
                <button type="button" className="guide-chip" onClick={() => onSelectPreset('ame26_blind')}>
                  AME2026 Blind Test
                </button>
                <button type="button" className="guide-chip" onClick={() => onSelectPreset('sn100_attn')}>
                  Magic ¹⁰⁰Sn Attention
                </button>
              </div>
            </div>
            <button
              type="button"
              className="guide-dismiss"
              onClick={onDismissGuide}
              aria-label="Dismiss quick start guide"
              title="Dismiss guide"
            >
              ×
            </button>
          </div>
        )}
        <div ref={stageRef} className="canvas-stage">
          <canvas
            ref={canvasRef}
            className={touchPanLocked ? 'chart-canvas touch-pan-active' : 'chart-canvas'}
            tabIndex={0}
            aria-label={`Nuclear chart canvas showing ${model} ${swipeEnabled ? 'before and after residuals' : spec.label}. Use mouse drag or pinch to pan and zoom, or arrow keys to pan.`}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerCancel}
            onPointerLeave={(e) => {
              if (e.pointerType !== 'touch') {
                dragRef.current.active = false;
              }
              setHoveredIdx(null);
            }}
            onDoubleClick={() =>
              setView((prev) => ({ ...prev, cellPx: Math.min(64, prev.cellPx * 1.6) }))
            }
            onKeyDown={(e) => {
              const step = 6;
              if (e.key === 'ArrowLeft') setView((v) => ({ ...v, cx: v.cx - step }));
              else if (e.key === 'ArrowRight') setView((v) => ({ ...v, cx: v.cx + step }));
              else if (e.key === 'ArrowUp') setView((v) => ({ ...v, cy: v.cy + step }));
              else if (e.key === 'ArrowDown') setView((v) => ({ ...v, cy: v.cy - step }));
              else if (e.key === '+' || e.key === '=')
                setView((v) => ({ ...v, cellPx: Math.min(64, v.cellPx * 1.25) }));
              else if (e.key === '-')
                setView((v) => ({ ...v, cellPx: Math.max(1.2, v.cellPx / 1.25) }));
              else if (e.key === '0') setView(computeFitView(size.w, size.h));
            }}
          />

          <div className="chart-toolbar-float">
            <div className="pill-group" role="group" aria-label="Chart zoom and framing">
              <button
                type="button"
                aria-label="Zoom in"
                onClick={() => setView((v) => ({ ...v, cellPx: Math.min(64, v.cellPx * 1.35) }))}
              >
                +
              </button>
              <button
                type="button"
                aria-label="Zoom out"
                onClick={() => setView((v) => ({ ...v, cellPx: Math.max(1.2, v.cellPx / 1.35) }))}
              >
                −
              </button>
              <button type="button" onClick={() => setView(computeFitView(size.w, size.h))}>
                Whole Chart
              </button>
              <button
                type="button"
                onClick={() => setView(computeFitView(size.w, size.h, 8, 172, 8, 110))}
              >
                Fit Measured
              </button>
              <button
                type="button"
                onClick={() =>
                  setView((prev) => ({ cx: selectedN, cy: selectedZ, cellPx: Math.max(prev.cellPx, 24) }))
                }
              >
                Center Selected
              </button>
              <button
                type="button"
                className="mobile-only-btn"
                aria-pressed={touchPanLocked}
                title="Toggle 1-finger chart drag on touchscreens (off lets you scroll the page)"
                onClick={() => setTouchPanLocked((v) => !v)}
              >
                {touchPanLocked ? 'Pan: On' : 'Pan: Off'}
              </button>
            </div>
          </div>

          {hlStats && (
            <div className={swipeEnabled ? 'hl-banner below-swipe' : 'hl-banner'} role="status">
              <span
                className="swatch-dot"
                style={{ background: hlStats.isD2Only ? hlPal.hlD2 : hlPal.hlPrimary }}
                aria-hidden="true"
              />
              <span>
                <strong>{hlStats.label}</strong> ({hlStats.total})
              </span>
              {hlStats.showD2Swatch && hlStats.d2 > 0 && (
                <>
                  <span className="swatch-dot" style={{ background: hlPal.hlD2 }} aria-hidden="true" />
                  <span>d=2 ({hlStats.d2})</span>
                </>
              )}
              <button type="button" className="btn btn-sm btn-ghost" onClick={onClearHighlight}>
                Clear
              </button>
            </div>
          )}

          {swipeEnabled && (
            <>
              <div className="swipe-badge" aria-live="polite">
                <button
                  type="button"
                  className="swipe-badge-btn"
                  aria-pressed={swipeRatio >= 0.99}
                  title="Show 100% Bare baseline"
                  onClick={() => setSwipeRatio(1)}
                >
                  Bare {model}
                </button>
                <button
                  type="button"
                  className="swipe-badge-btn"
                  aria-pressed={swipeRatio > 0.01 && swipeRatio < 0.99}
                  title="Split 50/50"
                  onClick={() => setSwipeRatio(0.5)}
                >
                  50/50
                </button>
                <button
                  type="button"
                  className="swipe-badge-btn"
                  aria-pressed={swipeRatio <= 0.01}
                  title="Show 100% NMGAT prediction"
                  onClick={() => setSwipeRatio(0)}
                >
                  {model}+NMGAT
                </button>
              </div>
              <button
                type="button"
                className="swipe-handle"
                style={{ left: `${swipeRatio * 100}%` }}
                role="slider"
                aria-label="Before and after swipe divider"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(swipeRatio * 100)}
                onPointerDown={(e) => {
                  e.stopPropagation();
                  swipeDragRef.current = true;
                  e.currentTarget.setPointerCapture(e.pointerId);
                }}
                onPointerMove={handleSwipeMove}
                onPointerUp={() => {
                  swipeDragRef.current = false;
                }}
                onPointerCancel={() => {
                  swipeDragRef.current = false;
                }}
                onLostPointerCapture={() => {
                  swipeDragRef.current = false;
                }}
                onDoubleClick={() => setSwipeRatio(0.5)}
                onKeyDown={(e) => {
                  if (e.key === 'ArrowLeft') setSwipeRatio((r) => Math.max(0, r - 0.04));
                  else if (e.key === 'ArrowRight') setSwipeRatio((r) => Math.min(1, r + 0.04));
                  else if (e.key === 'Home') setSwipeRatio(0);
                  else if (e.key === 'End') setSwipeRatio(1);
                }}
              >
                <span className="swipe-handle-line" />
                <span
                  className="swipe-handle-knob"
                  aria-hidden="true"
                  style={{ transform: `translate(${knobOffsetPx}px, -50%)` }}
                >
                  ⇄
                </span>
              </button>
            </>
          )}

          {hoveredInfo && (
            <div className="hover-readout num" aria-live="polite">
              <strong>{hoveredInfo.name}</strong> (Z={hoveredInfo.zi}, N={hoveredInfo.ni}) &middot;{' '}
              {hoveredInfo.in147 ? 'AME2026 New' : hoveredInfo.split} &middot;{' '}
              {swipeEnabled ? (
                <>
                  Bare: {fmtSignedMeV(hoveredInfo.bare)} MeV &rarr; NMGAT: {fmtSignedMeV(hoveredInfo.val)} MeV
                </>
              ) : (
                <>
                  {spec.shortLabel}: {spec.diverging ? fmtSignedMeV(hoveredInfo.val) : fmtMeV(hoveredInfo.val)} {spec.unit}
                </>
              )}{' '}
              &middot; Ensemble SD: {fmtMeV(hoveredInfo.sd)} MeV
            </div>
          )}
        </div>

        <div className="chart-legend-strip">
          <div className="colorbar-wrap">
            <span className="ctrl-label">
              {swipeEnabled
                ? `Residual E_pred − E_exp (MeV)`
                : `${spec.shortLabel} (${spec.unit})`}
            </span>
            <span className="mono" style={{ fontSize: '0.72rem' }}>{fmtLegendTick(activeRange[0])}</span>
            <span
              className="colorbar-gradient"
              style={{ background: cssLinearGradient(activeColormap) }}
              aria-hidden="true"
            />
            <span className="mono" style={{ fontSize: '0.72rem' }}>{fmtLegendTick(activeRange[1])}</span>
            {activeNormSpec.centerValue !== undefined && (
              <span className="ctrl-label">mid={activeNormSpec.centerValue}</span>
            )}
            <span className="ctrl-label">
              &middot; Grey = {!swipeEnabled && layer.startsWith('attn_') ? 'outside 3,564 graph' : 'unmeasured'}
            </span>
          </div>

          <div className="quick-chips">
            <span className="ctrl-label">Landmarks:</span>
            {[
              { label: '¹⁰⁰Sn', z: 50, n: 50 },
              { label: '¹⁰⁴Y', z: 39, n: 65 },
              { label: '¹³²Sn', z: 50, n: 82 },
              { label: '²⁰⁸Pb', z: 82, n: 126 },
              { label: '²²Si', z: 14, n: 8 },
            ].map((item) => (
              <button
                key={item.label}
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  onSelectNuclide(item.z, item.n);
                  setView((prev) => ({ cx: item.n, cy: item.z, cellPx: Math.max(prev.cellPx, 24) }));
                }}
              >
                {item.label}
              </button>
            ))}
          </div>
        </div>
      </section>
    );
  }
);
NuclideChartCanvas.displayName = 'NuclideChartCanvas';
