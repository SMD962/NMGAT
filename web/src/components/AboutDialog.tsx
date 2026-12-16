import React, { useEffect, useRef, useState } from 'react';
import { attachLightDismissFallback, closeDialogWithMotion } from '../lib/theme';
import type { ManifestVersion } from '../types/data';

interface AboutDialogProps {
  open: boolean;
  onClose: () => void;
  version: ManifestVersion;
}

const BIBTEX_TEXT = `@article{Shen2026NMGAT,
  title   = {Graph attention network for nuclear mass predictions with interpretable attention patterns},
  author  = {Shen, Boru and Lv, Bingfeng and Wang, Yongjia and Jiang, Junjun},
  year    = {2026},
  note    = {Manuscript in preparation; code and predictions at https://github.com/SMD962/NMGAT}
}`;

export const AboutDialog: React.FC<AboutDialogProps> = ({ open, onClose, version }) => {
  const dialogRef = useRef<HTMLDialogElement>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (open && !dialog.open) {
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
    const detachLightDismiss = attachLightDismissFallback(dialog, () => {
      void closeDialogWithMotion(dialog).then(() => onClose());
    });

    dialog.addEventListener('cancel', handleCancel);
    dialog.addEventListener('close', handleClose);
    return () => {
      dialog.removeEventListener('cancel', handleCancel);
      dialog.removeEventListener('close', handleClose);
      detachLightDismiss();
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

  const handleCopyBibtex = async () => {
    try {
      await navigator.clipboard.writeText(BIBTEX_TEXT);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      className="app-dialog"
      closedby="any"
      aria-labelledby="about-dialog-title"
    >
      <div className="dialog-head">
        <h1 id="about-dialog-title">About NMGAT Explorer &amp; Citation</h1>
        <button type="button" className="btn btn-sm" onClick={dismiss} aria-label="Close dialog">
          Close
        </button>
      </div>

      <div className="dialog-body">
        <p style={{ marginTop: 0 }}>
          <strong>Graph attention network for nuclear mass predictions with interpretable attention patterns</strong>
        </p>
        <p className="nuclide-sub" style={{ marginBottom: '0.65rem' }}>
          Boru Shen<sup>1</sup>, Bingfeng Lv<sup>2</sup>, Yongjia Wang<sup>3,*</sup>, Junjun Jiang<sup>1,*</sup>
          <br />
          <sup>1</sup> Harbin Institute of Technology &middot; <sup>2</sup> Institute of Modern Physics, CAS &middot;{' '}
          <sup>3</sup> Huzhou Normal University
          <br />
          Status: <strong>Manuscript in preparation</strong> &middot; Code &amp; Weights:{' '}
          <a href="https://github.com/SMD962/NMGAT" target="_blank" rel="noreferrer">
            github.com/SMD962/NMGAT
          </a>
        </p>

        <div className="section-card">
          <h2 className="section-title" style={{ marginBottom: '0.45rem' }}>
            Dataset Version &amp; Scientific Disclosures ({version.label})
          </h2>
          <ul style={{ margin: 0, paddingInlineStart: '1.15rem', display: 'grid', gap: '0.35rem' }}>
            <li>
              <strong>Sign convention:</strong> {version.residualConvention}
            </li>
            <li>
              <strong>Uncertainty dispersion:</strong> {version.uqNote}
            </li>
            <li>
              <strong>Base-model descriptors (v1.0):</strong> {version.modelNotes.DZ} {version.modelNotes.LDM}
            </li>
            <li>
              <strong>Attention coverage:</strong> {version.attentionCoverageNote}
            </li>
            <li>
              <strong>Prospective AME2026 benchmark:</strong> Evaluates the frozen AME2020-trained 200-seed ensembles
              directly against 2,592 experimental nuclides in AME2026 (147 new vs TrainA; 125 purely blind excluding NEW23;
              note that <sup>115</sup>Tc from NEW23 reverted to an estimated <code>#</code> entry in AME2026).
            </li>
          </ul>
        </div>

        <div className="section-card">
          <div className="section-header">
            <h2 className="section-title">BibTeX Citation</h2>
            <button type="button" className="btn btn-sm" onClick={handleCopyBibtex}>
              {copied ? 'Copied' : 'Copy BibTeX'}
            </button>
          </div>
          <pre className="bibtex-pre" role="region" aria-label="BibTeX entry" tabIndex={0}>
            <code>{BIBTEX_TEXT}</code>
          </pre>
        </div>
      </div>

      <div className="dialog-foot">
        <button type="button" className="btn btn-primary" onClick={dismiss} autoFocus>
          Done
        </button>
      </div>
    </dialog>
  );
};
