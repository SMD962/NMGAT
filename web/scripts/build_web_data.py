"""Build compact, verified static JSON datasets for the NMGAT Interactive Explorer.

Reads read-only project sources:
  - 01_code/nmgat-open-source/data/tables/3_trainA_predictions_7775.csv
  - 01_code/nmgat-open-source/data/processed/{WS4,DZ,LDM}/
  - 03_checkpoints/nmgat-checkpoints/{WS4-A,DZ-A,LDM-A}/seed_*/final.pt
  - 02_data/raw_datasets/mass.mas26 & mass_1.mas20.txt
  - 04_experiments/ame2026_comms_phys/advisor_briefing/*.csv

Outputs into public/data/:
  - manifest.json
  - v1/nuclides.json
  - v1/attention.json
  - v1/ame2026_summary.json
"""
from __future__ import annotations

import gzip
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
WEB_DIR = SCRIPT_DIR.parent
REPO_ROOT = WEB_DIR.parent
OS_ROOT = REPO_ROOT / "01_code" / "nmgat-open-source"
RAW_DIR = REPO_ROOT / "02_data" / "raw_datasets"
CKPT_ROOT = REPO_ROOT / "03_checkpoints" / "nmgat-checkpoints"
AME_EXP_ROOT = REPO_ROOT / "04_experiments" / "ame2026_comms_phys"
ATTN_REF_ROOT = REPO_ROOT / "01_code" / "standalone_scripts" / "cc_scripts" / "AttnPlot"

sys.path.insert(0, str(OS_ROOT))
sys.path.insert(0, str(AME_EXP_ROOT / "src"))

from src.constants import FEATURES  # noqa: E402
from src.model import MassNet  # noqa: E402
from src.training import TrainConfig, prepare_data, make_default_offsets, standardize_by_idx  # noqa: E402
from ame_parser import parse_ame_file  # noqa: E402
from prepare_splits import chebyshev_distance_map, classify_chart_side  # noqa: E402


DIRS: list[tuple[int, int]] = [
    (0, 0),
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
]
DIR_TO_SLOT = {d: i for i, d in enumerate(DIRS)}
DIAG_SET = {(1, 1), (1, -1), (-1, 1), (-1, -1)}
AX_SET = {(1, 0), (-1, 0), (0, 1), (0, -1)}


def rnum(val: float | np.floating | None, ndigits: int = 5) -> float | None:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, ndigits)


def write_json(path: Path, obj: Any) -> tuple[int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    path.write_bytes(raw)
    gz = gzip.compress(raw, compresslevel=9)
    return len(raw), len(gz)


def compute_subset_metrics(err_pred: np.ndarray, err_bare: np.ndarray, sd: np.ndarray, se: np.ndarray) -> dict[str, Any]:
    n = int(len(err_pred))
    if n == 0:
        return {"n": 0}
    rmsd_b = float(np.sqrt(np.mean(err_bare ** 2)))
    mae_b = float(np.mean(np.abs(err_bare)))
    rmsd_p = float(np.sqrt(np.mean(err_pred ** 2)))
    mae_p = float(np.mean(np.abs(err_pred)))
    tot = np.hypot(sd, se)
    cov1_m = float(np.mean(np.abs(err_pred) <= sd) * 100.0)
    cov1_c = float(np.mean(np.abs(err_pred) <= tot) * 100.0)
    cov2_c = float(np.mean(np.abs(err_pred) <= 2.0 * tot) * 100.0)
    chi2_m = float(np.mean((err_pred / np.maximum(sd, 1e-8)) ** 2))
    chi2_c = float(np.mean((err_pred / np.maximum(tot, 1e-8)) ** 2))
    wins = int(np.sum(np.abs(err_pred) < np.abs(err_bare)))
    diff = np.abs(err_bare) - np.abs(err_pred)
    w_p = float(stats.wilcoxon(diff).pvalue) if n >= 5 and np.any(diff != 0) else None
    return {
        "n": n,
        "bareRmsd": rnum(rmsd_b, 4),
        "bareMae": rnum(mae_b, 4),
        "nmgatRmsd": rnum(rmsd_p, 4),
        "nmgatMae": rnum(mae_p, 4),
        "relImpPct": rnum((rmsd_b - rmsd_p) / rmsd_b * 100.0 if rmsd_b > 0 else 0.0, 2),
        "wins": wins,
        "winRatePct": rnum(wins / n * 100.0, 2),
        "meanSd": rnum(float(np.mean(sd)), 4),
        "cov1sModelPct": rnum(cov1_m, 1),
        "cov1sCombPct": rnum(cov1_c, 1),
        "cov2sCombPct": rnum(cov2_c, 1),
        "chi2NuModel": rnum(chi2_m, 2),
        "chi2NuComb": rnum(chi2_c, 2),
        "wilcoxonP": w_p,
    }


def build_nuclides_and_ame2026(out_v1: Path) -> tuple[float, dict[str, tuple[int, int]]]:
    df_pred = pd.read_csv(OS_ROOT / "data" / "tables" / "3_trainA_predictions_7775.csv")
    df_new23_test = pd.read_csv(OS_ROOT / "data" / "processed" / "WS4" / "test.csv")
    df_new147 = pd.read_csv(AME_EXP_ROOT / "advisor_briefing" / "new147_detailed_predictions.csv")
    df_obs = pd.read_csv(AME_EXP_ROOT / "advisor_briefing" / "derived_observables_ame2026.csv")
    df_sn100 = pd.read_csv(AME_EXP_ROOT / "advisor_briefing" / "sn100_region_ame2026.csv")

    new23_exp_map = {
        (int(r["Z"]), int(r["N"])): float(r["Eexp"])
        for _, r in df_new23_test.iterrows()
    }
    assert len(new23_exp_map) == 23, f"Expected 23 test nuclides, got {len(new23_exp_map)}"

    ame26_all = parse_ame_file(RAW_DIR / "mass.mas26")
    be_4he = float(ame26_all[(2, 2)].be_mev)

    # Sort deterministically by (Z, N)
    df_pred = df_pred.sort_values(["Z", "N"]).reset_index(drop=True)
    n_tot = len(df_pred)
    assert n_tot == 7775, f"Expected 7775 nuclides, got {n_tot}"

    train_keys = {
        (int(r["Z"]), int(r["N"]))
        for _, r in df_pred[df_pred["Split"] == "Train"].iterrows()
    }
    all_keys = [(int(z), int(n)) for z, n in zip(df_pred["Z"], df_pred["N"])]
    d_map = chebyshev_distance_map(train_keys, all_keys)

    new147_map = {
        (int(r["Z"]), int(r["N"])): r
        for _, r in df_new147.iterrows()
    }
    assert len(new147_map) == 147, f"Expected 147 new AME2026 nuclides, got {len(new147_map)}"

    # Verify NEW23 RMSDs against WS4/test.csv Eexp
    df_test = df_pred[df_pred["Split"] == "Test"]
    test_eexp = np.array([new23_exp_map[(int(r["Z"]), int(r["N"]))] for _, r in df_test.iterrows()])
    for m, expected in [("WS4", 0.392), ("DZ", 0.418), ("LDM", 0.523)]:
        rmsd_test = float(np.sqrt(np.mean((df_test[f"{m}_NMGAT_MeV"].to_numpy() - test_eexp) ** 2)))
        print(f"  [NEW23 verify] {m}: {rmsd_test:.4f} MeV (expected ~{expected})")
        assert abs(rmsd_test - expected) < 0.002, f"{m} NEW23 RMSD mismatch: {rmsd_test:.4f} vs {expected}"

    z_arr: list[int] = []
    n_arr: list[int] = []
    el_arr: list[str] = []
    split_arr: list[str] = []
    be20_arr: list[float | None] = []
    s20_arr: list[float | None] = []
    be26_arr: list[float | None] = []
    s26_arr: list[float | None] = []
    ame26_est_arr: list[bool] = []
    new147_arr: list[bool] = []
    blind125_arr: list[bool] = []
    dmin_arr: list[int] = []
    side_arr: list[str] = []
    rev_arr: list[float | None] = []

    models_data: dict[str, dict[str, list[float]]] = {
        m: {"bare": [], "nmgat": [], "sd": []} for m in ("WS4", "DZ", "LDM")
    }

    new23_revisions: list[dict[str, Any]] = []

    for _, r in df_pred.iterrows():
        z = int(r["Z"])
        n = int(r["N"])
        k = (z, n)
        sp = str(r["Split"])
        z_arr.append(z)
        n_arr.append(n)
        el_arr.append(str(r["Element"]))
        split_arr.append(sp)

        be20_raw = float(r["BE_exp_MeV"]) if pd.notna(r["BE_exp_MeV"]) else new23_exp_map.get(k)
        be20 = rnum(be20_raw, 6) if be20_raw is not None else None
        s20 = rnum(r["sigma_exp_MeV"], 6) if pd.notna(r["sigma_exp_MeV"]) else None
        be20_arr.append(be20)
        s20_arr.append(s20)

        v26 = ame26_all.get(k)
        if v26 is not None and not v26.is_estimated:
            be26_arr.append(rnum(v26.be_mev, 6))
            s26_arr.append(rnum(v26.sigma_exp_mev, 6))
            ame26_est_arr.append(False)
        elif v26 is not None and v26.is_estimated:
            be26_arr.append(None)
            s26_arr.append(None)
            ame26_est_arr.append(True)
        else:
            be26_arr.append(None)
            s26_arr.append(None)
            ame26_est_arr.append(False)

        in147 = k in new147_map
        is_blind = in147 and (not bool(new147_map[k]["in_new23"]))
        new147_arr.append(in147)
        blind125_arr.append(is_blind)

        dmin = 0 if sp == "Train" else int(d_map[k])
        dmin_arr.append(dmin)
        side = "train" if sp == "Train" else classify_chart_side(train_keys, k)
        side_arr.append(side)

        if be20_raw is not None and v26 is not None and not v26.is_estimated:
            rev = round(float(v26.be_mev) - be20_raw, 6)
        else:
            rev = None
        rev_arr.append(rev)

        if sp == "Test":
            assert be20_raw is not None
            new23_revisions.append({
                "nuclide": str(r["Nuclide"]),
                "z": z,
                "n": n,
                "a": int(r["A"]),
                "be20MeV": rnum(be20_raw, 5),
                "sigma20MeV": s20,
                "be26MeV": rnum(v26.be_mev, 5) if (v26 is not None and not v26.is_estimated) else None,
                "sigma26MeV": rnum(v26.sigma_exp_mev, 5) if (v26 is not None and not v26.is_estimated) else None,
                "ame26IsEstimated": bool(v26 is not None and v26.is_estimated),
                "ame26EstimatedBeMeV": rnum(v26.be_mev, 5) if (v26 is not None and v26.is_estimated) else None,
                "deltaBeMeV": rnum(rev, 5) if rev is not None else None,
                "ws4NmgatErr26MeV": rnum(float(r["WS4_NMGAT_MeV"]) - v26.be_mev, 5) if (v26 is not None and not v26.is_estimated) else None,
                "ws4NmgatErr20MeV": rnum(float(r["WS4_NMGAT_MeV"]) - be20_raw, 5),
            })

        for m in ("WS4", "DZ", "LDM"):
            models_data[m]["bare"].append(round(float(r[f"{m}_bare_MeV"]), 5))
            models_data[m]["nmgat"].append(round(float(r[f"{m}_NMGAT_MeV"]), 5))
            models_data[m]["sd"].append(round(float(r[f"{m}_NMGAT_std_MeV"]), 5))

    nuclides_payload = {
        "version": "v1",
        "count": n_tot,
        "columns": {
            "z": z_arr,
            "n": n_arr,
            "el": el_arr,
            "split": split_arr,
            "be20": be20_arr,
            "s20": s20_arr,
            "be26": be26_arr,
            "s26": s26_arr,
            "ame26Est": ame26_est_arr,
            "new147": new147_arr,
            "blind125": blind125_arr,
            "dMin": dmin_arr,
            "side": side_arr,
            "rev": rev_arr,
        },
        "models": models_data,
    }
    sizes: dict[str, tuple[int, int]] = {}
    sizes["nuclides.json"] = write_json(out_v1 / "nuclides.json", nuclides_payload)

    # Verify AME2026 headline numbers
    ws4_147_rmsd = float(np.sqrt(np.mean(df_new147["WS4_NMGAT_err_MeV"].to_numpy() ** 2)))
    ws4_125_rmsd = float(np.sqrt(np.mean(df_new147[~df_new147["in_new23"]]["WS4_NMGAT_err_MeV"].to_numpy() ** 2)))
    assert abs(ws4_147_rmsd - 0.2572) < 0.001, f"WS4 147 RMSD mismatch: {ws4_147_rmsd}"
    assert abs(ws4_125_rmsd - 0.2623) < 0.001, f"WS4 125 RMSD mismatch: {ws4_125_rmsd}"

    # Build AME2026 subset summary
    revised_keys = {
        (x["z"], x["n"])
        for x in new23_revisions
        if x["deltaBeMeV"] is not None and abs(x["deltaBeMeV"]) > 0.05
    }
    assert len(revised_keys) == 6, f"Expected 6 NEW23 revised nuclides > 50 keV, got {len(revised_keys)}"

    subset_defs = [
        ("all_147", "All New AME2026", np.ones(len(df_new147), dtype=bool)),
        ("blind_125", "Purely Blind (excl. NEW23)", ~df_new147["in_new23"].to_numpy()),
        ("new23_22", "NEW23 in AME2026", df_new147["in_new23"].to_numpy()),
        ("d_eq_1", "1-Step Boundary (d=1)", df_new147["d_min"].to_numpy() == 1),
        ("d_ge_2", "2-Step Extrapolation (d=2)", df_new147["d_min"].to_numpy() >= 2),
        ("excl_Z8_N8", "Excl. Z=8 or N=8", ((df_new147["Z"] > 8) & (df_new147["N"] > 8)).to_numpy()),
        ("A_ge_40", "A >= 40", (df_new147["A"] >= 40).to_numpy()),
        (
            "revised_6",
            "Revised NEW23 (|Delta B| > 50 keV)",
            np.array([(int(z), int(n)) in revised_keys for z, n in zip(df_new147["Z"], df_new147["N"])]),
        ),
    ]

    subsets_out = []
    for sid, label, mask in subset_defs:
        sub = df_new147[mask]
        se = sub["sigma_exp_MeV"].to_numpy()
        metrics_by_model = {}
        for m in ("WS4", "DZ", "LDM"):
            eb = sub[f"{m}_bare_err_MeV"].to_numpy()
            en = sub[f"{m}_NMGAT_err_MeV"].to_numpy()
            sd = sub[f"{m}_NMGAT_std_MeV"].to_numpy()
            metrics_by_model[m] = compute_subset_metrics(en, eb, sd, se)
        subsets_out.append({
            "id": sid,
            "label": label,
            "n": int(len(sub)),
            "models": metrics_by_model,
        })

    derived_out = []
    for _, r in df_obs.iterrows():
        derived_out.append({
            "observable": str(r["Observable"]),
            "model": str(r["Model"]),
            "n": int(r["n"]),
            "bareRmsd": rnum(r["Bare_RMSD_MeV"], 4),
            "nmgatRmsd": rnum(r["NMGAT_RMSD_MeV"], 4),
            "bareMae": rnum(r["Bare_MAE_MeV"], 4),
            "nmgatMae": rnum(r["NMGAT_MAE_MeV"], 4),
            "relImpPct": rnum(r["Rel_RMSD_Reduction_pct"], 2),
            "wins": int(r["Win_count"]),
            "wilcoxonP": float(r["Wilcoxon_p"]) if pd.notna(r["Wilcoxon_p"]) else None,
        })

    sn100_out = []
    for _, r in df_sn100.iterrows():
        sn100_out.append({
            "nuclide": str(r["Nuclide"]),
            "z": int(r["Z"]),
            "n": int(r["N"]),
            "ame20MeV": rnum(r["AME20_MeV"], 5),
            "ame20Est": bool(r["AME20_est"]),
            "ame26MeV": rnum(r["AME26_MeV"], 5),
            "ame26UncMeV": rnum(r["AME26_unc_MeV"], 5),
            "ws4BareMeV": rnum(r["WS4_bare_MeV"], 5),
            "trainAMeV": rnum(r["TrainA_MeV"], 5),
            "trainBMeV": rnum(r["TrainB_MeV"], 5) if pd.notna(r["TrainB_MeV"]) else None,
        })

    new23_revisions.sort(key=lambda x: abs(x["deltaBeMeV"]) if x["deltaBeMeV"] is not None else -1.0, reverse=True)

    ame26_payload = {
        "subsets": subsets_out,
        "derivedObservables": derived_out,
        "sn100Region": sn100_out,
        "new23Revisions": new23_revisions,
    }
    sizes["ame2026_summary.json"] = write_json(out_v1 / "ame2026_summary.json", ame26_payload)
    return be_4he, sizes


@torch.no_grad()
def extract_model_attention(model_name: str, cfg_json: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    cfg = TrainConfig(
        data_path=OS_ROOT / "data" / "processed" / model_name,
        train_csv="train.csv",
        test_csv="test.csv",
        unlabeled_csv="unlabeled.csv",
        device="cpu",
        neighbor_offsets=make_default_offsets(int(cfg_json["radius"]), True),
        hidden_dim=int(cfg_json["hidden_dim"]),
        heads=int(cfg_json["heads"]),
        dropout=float(cfg_json["dropout"]),
        concat=bool(cfg_json["concat"]),
        norm=cfg_json["norm"],
    )
    data = prepare_data(cfg, feature_cols=FEATURES)
    x_std, _, _ = standardize_by_idx(data.x, data.train_idx)
    edge_index = data.edge_index
    coords = np.array(data.coords, dtype=int)
    Zc, Nc = coords[:, 0], coords[:, 1]
    n_nodes = len(coords)
    assert n_nodes == 3564, f"Expected 3564 small graph nodes for {model_name}, got {n_nodes}"

    # Precompute edge -> (target_node, slot_index) mapping once (same graph for all 200 seeds)
    tgt_all = edge_index[1].cpu().numpy()
    src_all = edge_index[0].cpu().numpy()
    dZ_all = Zc[src_all] - Zc[tgt_all]
    dN_all = Nc[src_all] - Nc[tgt_all]
    slot_all = np.array([DIR_TO_SLOT[(int(dz), int(dn))] for dz, dn in zip(dZ_all, dN_all)], dtype=int)
    is_self = slot_all == 0
    is_nbr = ~is_self
    is_ax = (slot_all >= 1) & (slot_all <= 4)
    is_diag = slot_all >= 5

    # Geometry: present neighbor mask + uniform drift + degree
    present = np.zeros((n_nodes, 9), dtype=bool)
    present[tgt_all, slot_all] = True
    deg = np.sum(present[:, 1:], axis=1).astype(int)
    unif_dZ = np.zeros(n_nodes, dtype=float)
    unif_dN = np.zeros(n_nodes, dtype=float)
    np.add.at(unif_dZ, tgt_all[is_nbr], dZ_all[is_nbr].astype(float))
    np.add.at(unif_dN, tgt_all[is_nbr], dN_all[is_nbr].astype(float))
    with np.errstate(divide="ignore", invalid="ignore"):
        unif_Z = np.where(deg > 0, unif_dZ / deg, np.nan)
        unif_N = np.where(deg > 0, unif_dN / deg, np.nan)

    diag_cnt = np.sum(present[:, 5:], axis=1).astype(float)
    ax_cnt = np.sum(present[:, 1:5], axis=1).astype(float)

    ckpt_dir = CKPT_ROOT / f"{model_name}-A"
    seeds = sorted(ckpt_dir.glob("seed_*/final.pt"))
    n_seeds = len(seeds)
    assert n_seeds == 200, f"Expected 200 seeds in {ckpt_dir}, got {n_seeds}"

    # Accumulators
    slot_sum = np.zeros((2, n_nodes, 9), dtype=np.float64)
    ent_sum = np.zeros((2, n_nodes), dtype=np.float64)
    diag_sum = np.zeros((2, n_nodes), dtype=np.float64)
    ax_sum = np.zeros((2, n_nodes), dtype=np.float64)
    nbr_sum = np.zeros((2, n_nodes), dtype=np.float64)
    dz_sum = np.zeros((2, n_nodes), dtype=np.float64)
    dn_sum = np.zeros((2, n_nodes), dtype=np.float64)

    net = MassNet(
        in_dim=len(FEATURES),
        hidden_dim=cfg.hidden_dim,
        heads=cfg.heads,
        dropout=cfg.dropout,
        concat=cfg.concat,
        norm=cfg.norm,
    )
    net.eval()

    for si, pt in enumerate(seeds):
        sd = torch.load(pt, map_location="cpu", weights_only=True)
        if "n_averaged" in sd:
            sd = {k.removeprefix("module."): v for k, v in sd.items() if k != "n_averaged"}
        else:
            sd = {k.removeprefix("module."): v for k, v in sd.items()}
        net.load_state_dict(sd, strict=True)

        cur = net.stem(x_std)
        for li in range(2):
            out, (ei, alpha) = net.gnn.convs[li](cur, edge_index, return_attention_weights=True)
            a = alpha.mean(dim=1).cpu().numpy().astype(np.float64)

            if si == 0 and li == 0:
                tgt = ei[1].cpu().numpy()
                src = ei[0].cpu().numpy()
                dz = Zc[src] - Zc[tgt]
                dn = Nc[src] - Nc[tgt]
                slots = np.array([DIR_TO_SLOT[(int(z0), int(n0))] for z0, n0 in zip(dz, dn)], dtype=int)
                cached_tgt = tgt
                cached_dz = dz
                cached_dn = dn
                cached_slots = slots
                cached_nbr = slots != 0
                cached_ax = (slots >= 1) & (slots <= 4)
                cached_diag = slots >= 5
                present[cached_tgt, cached_slots] = True
            else:
                assert ei.shape[1] == len(cached_tgt)

            np.add.at(slot_sum[li], (cached_tgt, cached_slots), a)
            np.add.at(ent_sum[li], cached_tgt, -a * np.log(a + 1e-12))
            np.add.at(nbr_sum[li], cached_tgt[cached_nbr], a[cached_nbr])
            np.add.at(dz_sum[li], cached_tgt[cached_nbr], a[cached_nbr] * cached_dz[cached_nbr])
            np.add.at(dn_sum[li], cached_tgt[cached_nbr], a[cached_nbr] * cached_dn[cached_nbr])
            np.add.at(diag_sum[li], cached_tgt[cached_diag], a[cached_diag])
            np.add.at(ax_sum[li], cached_tgt[cached_ax], a[cached_ax])

            cur = out
            if li == 0:
                if net.gnn.norms is not None:
                    cur = net.gnn.norms[0](cur)
                cur = net.gnn.act(cur)

        if (si + 1) % 50 == 0:
            print(f"  [{model_name}] {si + 1}/{n_seeds} seeds ({time.time() - t0:.1f}s)")

    slot_mean = slot_sum / n_seeds
    ent_mean = ent_sum / n_seeds
    nbr_mean = nbr_sum / n_seeds
    dz_mean = dz_sum / n_seeds
    dn_mean = dn_sum / n_seeds
    diag_mean = diag_sum / n_seeds
    ax_mean = ax_sum / n_seeds

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_l = (diag_mean / diag_cnt[None, :]) / (ax_mean / ax_cnt[None, :])
        ratio_l[:, (diag_cnt < 1) | (ax_cnt < 1)] = np.nan

        ratio_comb = ((diag_mean[0] + diag_mean[1]) / (2.0 * diag_cnt)) / (
            (ax_mean[0] + ax_mean[1]) / (2.0 * ax_cnt)
        )
        ratio_comb[(diag_cnt < 1) | (ax_cnt < 1)] = np.nan

        drift_z = np.where(nbr_mean > 0, dz_mean / nbr_mean, np.nan)
        drift_n = np.where(nbr_mean > 0, dn_mean / nbr_mean, np.nan)

    # Cross-check against reference .npz files!
    if model_name == "WS4":
        ref = np.load(ATTN_REF_ROOT / "rich_attn.npz")
        ref_map = {(int(z), int(n)): i for i, (z, n) in enumerate(zip(ref["Zc"], ref["Nc"]))}
        order = np.array([ref_map[(int(z), int(n))] for z, n in zip(Zc, Nc)])
        for li in (0, 1):
            diff_ratio = np.nanmax(np.abs(ratio_l[li] - ref["ratio"][li, order]))
            diff_self = np.max(np.abs(slot_mean[li, :, 0] - ref["self_att"][li, order]))
            diff_ent = np.max(np.abs(ent_mean[li] - ref["ent"][li, order]))
            diff_dz = np.nanmax(np.abs(drift_z[li] - ref["driftZ"][li, order]))
            diff_dn = np.nanmax(np.abs(drift_n[li] - ref["driftN"][li, order]))
            print(
                f"  [WS4 L{li + 1} ref check] max diff ratio={diff_ratio:.2e}, "
                f"self={diff_self:.2e}, ent={diff_ent:.2e}, dZ={diff_dz:.2e}, dN={diff_dn:.2e}"
            )
            assert diff_ratio < 1e-4 and diff_self < 1e-4 and diff_ent < 1e-4
            assert diff_dz < 1e-4 and diff_dn < 1e-4
    else:
        ref = np.load(ATTN_REF_ROOT / model_name / "ratio_data.npz")
        ref_map = {(int(z), int(n)): i for i, (z, n) in enumerate(zip(ref["Zc"], ref["Nc"]))}
        order = np.array([ref_map[(int(z), int(n))] for z, n in zip(Zc, Nc)])
        diff_r1 = np.nanmax(np.abs(ratio_l[0] - ref["r_layer1"][order]))
        diff_r2 = np.nanmax(np.abs(ratio_l[1] - ref["r_layer2"][order]))
        diff_rc = np.nanmax(np.abs(ratio_comb - ref["r_combined"][order]))
        print(
            f"  [{model_name} ref check] max diff r1={diff_r1:.2e}, r2={diff_r2:.2e}, rc={diff_rc:.2e}"
        )
        assert diff_r1 < 1e-4 and diff_r2 < 1e-4 and diff_rc < 1e-4

    # Pack into deterministic (Z, N) sorted order
    sort_idx = np.lexsort((Nc, Zc))

    def pack_weights(w_arr: np.ndarray) -> list[list[float | None]]:
        out_rows: list[list[float | None]] = []
        for idx in sort_idx:
            row: list[float | None] = []
            for s in range(9):
                if present[idx, s]:
                    row.append(round(float(w_arr[idx, s]), 4))
                else:
                    row.append(None)
            out_rows.append(row)
        return out_rows

    return {
        "Zc_sorted": Zc[sort_idx].tolist(),
        "Nc_sorted": Nc[sort_idx].tolist(),
        "deg_sorted": deg[sort_idx].tolist(),
        "unifZ_sorted": [rnum(v, 4) for v in unif_Z[sort_idx]],
        "unifN_sorted": [rnum(v, 4) for v in unif_N[sort_idx]],
        "payload": {
            "l1W": pack_weights(slot_mean[0]),
            "l2W": pack_weights(slot_mean[1]),
            "ratioL1": [rnum(v, 4) for v in ratio_l[0, sort_idx]],
            "ratioL2": [rnum(v, 4) for v in ratio_l[1, sort_idx]],
            "ratioComb": [rnum(v, 4) for v in ratio_comb[sort_idx]],
            "selfL1": [rnum(v, 4) for v in slot_mean[0, sort_idx, 0]],
            "selfL2": [rnum(v, 4) for v in slot_mean[1, sort_idx, 0]],
            "entL1": [rnum(v, 4) for v in ent_mean[0, sort_idx]],
            "entL2": [rnum(v, 4) for v in ent_mean[1, sort_idx]],
            "driftZL1": [rnum(v, 4) for v in drift_z[0, sort_idx]],
            "driftNL1": [rnum(v, 4) for v in drift_n[0, sort_idx]],
            "driftZL2": [rnum(v, 4) for v in drift_z[1, sort_idx]],
            "driftNL2": [rnum(v, 4) for v in drift_n[1, sort_idx]],
        },
    }


def main() -> None:
    out_data = WEB_DIR / "public" / "data"
    out_v1 = out_data / "v1"
    out_v1.mkdir(parents=True, exist_ok=True)

    print("Step 1/3: Building nuclides + AME2026 summary...")
    be_4he, sizes = build_nuclides_and_ame2026(out_v1)

    print("Step 2/3: Extracting 200-seed GATv2 attention weights (WS4, DZ, LDM)...")
    cfg_json = json.loads((OS_ROOT / "configs" / "aligned.json").read_text(encoding="utf-8"))
    attn_models: dict[str, Any] = {}
    base_coords = None
    for m in ("WS4", "DZ", "LDM"):
        res = extract_model_attention(m, cfg_json)
        coords_pair = (res["Zc_sorted"], res["Nc_sorted"])
        if base_coords is None:
            base_coords = coords_pair
            base_deg = res["deg_sorted"]
            base_unifZ = res["unifZ_sorted"]
            base_unifN = res["unifN_sorted"]
        else:
            assert coords_pair == base_coords, f"{m} small-graph coordinates differ from WS4!"
        attn_models[m] = res["payload"]

    assert base_coords is not None
    attention_payload = {
        "version": "v1",
        "count": len(base_coords[0]),
        "dirs": DIRS,
        "z": base_coords[0],
        "n": base_coords[1],
        "deg": base_deg,
        "unifZ": base_unifZ,
        "unifN": base_unifN,
        "models": attn_models,
    }
    sizes["attention.json"] = write_json(out_v1 / "attention.json", attention_payload)

    print("Step 3/3: Writing manifest.json...")
    manifest = {
        "defaultVersion": "v1",
        "versions": [
            {
                "id": "v1",
                "label": "v1.0 · AME2020-trained",
                "subtitle": "200-seed GATv2 ensembles trained on AME2020 TrainA (2,456 nuclides), prospectively benchmarked on AME2026.",
                "trainedOn": "AME2020 (TrainA, 2,456 nuclides)",
                "evaluatedOn": [
                    "NEW23 (23 post-AME2020 nuclides)",
                    "AME2026 (2,592 exp; 147 new, 125 purely blind)",
                ],
                "models": ["WS4", "DZ", "LDM"],
                "modelNotes": {
                    "WS4": "Weizsacker-Skyrme WS4 baseline + 17-feature 2-layer GATv2 correction (200 seeds).",
                    "DZ": "Duflo-Zuker baseline + GATv2 correction (200 seeds; v1.0 retains WS4 E_sh and E_def input descriptors as in TrainA).",
                    "LDM": "Liquid Drop Model baseline + GATv2 correction (200 seeds; v1.0 retains WS4 E_sh and E_def input descriptors as in TrainA).",
                },
                "residualConvention": "Residual = E_pred - E_exp (MeV), matching the published prediction tables.",
                "uqNote": "Ensemble SD is the 200-seed model dispersion; it reflects initialization spread rather than calibrated total extrapolation uncertainty.",
                "attentionCoverageNote": "200-seed GATv2 attention weights are tabulated on the 3,564-node training/validation graph (TrainA + NEW23 + 1,085 relay nuclides). The 4,211 enlarged-graph-only nuclides display predictions without small-graph attention maps.",
                "files": {
                    "nuclides": "data/v1/nuclides.json",
                    "attention": "data/v1/attention.json",
                    "ame2026": "data/v1/ame2026_summary.json",
                },
            }
        ],
        "constants": {
            "be4HeMeV": round(be_4he, 6),
            "deltaNpMeV": 0.782347,
            "magicZ": [8, 20, 28, 50, 82, 126],
            "magicN": [8, 20, 28, 50, 82, 126, 184],
        },
    }
    sizes["manifest.json"] = write_json(out_data / "manifest.json", manifest)

    tot_raw = sum(v[0] for v in sizes.values())
    tot_gz = sum(v[1] for v in sizes.values())
    print("\n=== OUTPUT PAYLOAD SUMMARY ===")
    for fname, (raw_b, gz_b) in sizes.items():
        print(f"  {fname:24s}: {raw_b / 1024:8.1f} KB raw | {gz_b / 1024:7.1f} KB gzip")
    print(f"  {'TOTAL':24s}: {tot_raw / 1024:8.1f} KB raw | {tot_gz / 1024:7.1f} KB gzip")


if __name__ == "__main__":
    main()
