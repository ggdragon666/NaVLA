#!/usr/bin/env python3
"""
Usage example:
python stats_compare.py --methodA navla_stage3_v6.1 --methodB navid_runname --seeds 100 200 300 --results_root tmp/eval --out_dir stats_out
"""

import argparse, os, glob, json, numpy as np, pandas as pd
from collections import defaultdict
from scipy import stats
import math
import random
from tqdm import tqdm

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def collect_results(root, method, seed):
    """
    Expect file tree like:
      {root}/{method}/seed{seed}/log/*.json
    Each json has "id", "success", "spl", "metrics": {"ndtw":..., "path_length":..., ...}
    Return dict: id -> metric-dict
    """
    pattern = os.path.join(root, method, f"seed{seed}", "log", "*.json")
    files = glob.glob(pattern)
    data = {}
    for p in files:
        try:
            j = load_json(p)
            eid = j.get("id") or j.get("episode_id") or os.path.basename(p)
            # normalize some fields
            success = float(j.get("success") or j.get("metrics",{}).get("success", 0.0))
            spl = float(j.get("spl") or j.get("metrics",{}).get("spl", math.nan))
            ndtw = float(j.get("metrics",{}).get("ndtw", math.nan))
            ne = float(j.get("distance_to_goal", j.get("metrics",{}).get("distance_to_goal", math.nan)))
            path_length = float(j.get("path_length", j.get("metrics",{}).get("path_length", math.nan)))
            data[eid] = {
                "success": success,
                "spl": spl,
                "ndtw": ndtw,
                "ne": ne,
                "path_length": path_length
            }
        except Exception as e:
            print("Failed read", p, e)
    return data

def paired_permutation_test(arrA, arrB, n_perm=5000, seed=0):
    # arrA, arrB: arrays over episodes (paired)
    rng = random.Random(seed)
    obs = float(np.mean(arrA - arrB))
    M = len(arrA)
    count = 0
    for _ in range(n_perm):
        signs = [rng.choice([1, -1]) for _ in range(M)]
        diff = np.mean(signs * (arrA - arrB))
        if abs(diff) >= abs(obs):
            count += 1
    p = (count + 1) / (n_perm + 1)
    return obs, p

def bootstrap_ci_diff(arrA, arrB, n_boot=5000, seed=0):
    rng = np.random.RandomState(seed)
    M = len(arrA)
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, M, size=M)
        a = np.mean(arrA[idx])
        b = np.mean(arrB[idx])
        diffs.append(a - b)
    diffs = np.array(diffs)
    lo = np.percentile(diffs, 2.5)
    hi = np.percentile(diffs, 97.5)
    return (lo, hi, diffs.mean())

def cohen_d_paired(x, y):
    diff = x - y
    return np.mean(diff) / (np.std(diff, ddof=1) + 1e-12)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methodA", required=True)
    parser.add_argument("--methodB", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--results_root", default="tmp/eval")
    parser.add_argument("--out_dir", default="tmp/eval/a_stats_234")
    parser.add_argument("--n_perm", type=int, default=5000)
    parser.add_argument("--n_boot", type=int, default=5000)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # collect per-seed per-episode dicts
    per_seed_A = {}
    per_seed_B = {}
    for seed in args.seeds:
        per_seed_A[seed] = collect_results(args.results_root, args.methodA, seed)
        per_seed_B[seed] = collect_results(args.results_root, args.methodB, seed)
        print(f"seed {seed}: methodA {len(per_seed_A[seed])} files, methodB {len(per_seed_B[seed])} files")

    # get common episode ids that exist for ALL seeds and BOTH methods
    common_ids = None
    for seed in args.seeds:
        ids_a = set(per_seed_A[seed].keys())
        ids_b = set(per_seed_B[seed].keys())
        if common_ids is None:
            common_ids = ids_a & ids_b
        else:
            common_ids = common_ids & ids_a & ids_b
    common_ids = sorted(list(common_ids))
    print(f"Common episodes across all seeds and methods: {len(common_ids)}")
    if len(common_ids) == 0:
        raise RuntimeError("No common episode IDs found. Check file paths and ids.")

    # build arrays: for each seed, for each episode: metric
    metrics = ["success", "spl", "ndtw", "ne", "path_length"]
    # dict: metric -> seed -> np.array(len(common_ids))
    A_arr = {m: [] for m in metrics}
    B_arr = {m: [] for m in metrics}

    for seed in args.seeds:
        A_list = []
        B_list = []
        for m in metrics:
            A_list.append(np.array([per_seed_A[seed][eid][m] for eid in common_ids], dtype=float))
            B_list.append(np.array([per_seed_B[seed][eid][m] for eid in common_ids], dtype=float))
        # append per metric
        for i,m in enumerate(metrics):
            A_arr[m].append(A_list[i])
            B_arr[m].append(B_list[i])

    # Convert to arrays shape (K, M)
    for m in metrics:
        A_arr[m] = np.stack(A_arr[m], axis=0)  # K x M
        B_arr[m] = np.stack(B_arr[m], axis=0)

    # Save per-episode CSV for one method as example and also combined
    rows = []
    K = len(args.seeds)
    M = len(common_ids)
    for idx,eid in enumerate(common_ids):
        row = {"episode_id": eid}
        for s_i,seed in enumerate(args.seeds):
            for m in metrics:
                row[f"A_seed{seed}_{m}"] = float(A_arr[m][s_i, idx])
                row[f"B_seed{seed}_{m}"] = float(B_arr[m][s_i, idx])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, "per_episode_all_seeds.csv"), index=False)
    print("Saved per-episode CSV.")

    # Now compute per-seed mean over episodes -> vector length K
    summary = {}
    for m in metrics:
        A_mean_per_seed = A_arr[m].mean(axis=1)
        B_mean_per_seed = B_arr[m].mean(axis=1)
        summary[m] = {
            "A_mean": float(A_mean_per_seed.mean()),
            "A_std": float(A_mean_per_seed.std(ddof=1)),
            "B_mean": float(B_mean_per_seed.mean()),
            "B_std": float(B_mean_per_seed.std(ddof=1)),
            "A_per_seed": list(map(float, A_mean_per_seed)),
            "B_per_seed": list(map(float, B_mean_per_seed))
        }

        # paired t-test on per-seed means
        try:
            t_stat, p_t = stats.ttest_rel(A_mean_per_seed, B_mean_per_seed)
        except Exception as e:
            t_stat, p_t = (None, None)
        # Wilcoxon
        try:
            w_stat, p_w = stats.wilcoxon(A_mean_per_seed, B_mean_per_seed)
        except Exception as e:
            w_stat, p_w = (None, None)
        summary[m].update({"t_stat": t_stat, "p_t": p_t, "w_stat": w_stat, "p_w": p_w})

        # permutation / bootstrap across episodes aggregated across seeds:
        # compute per-episode mean across seeds (shape M)
        per_ep_mean_A = A_arr[m].mean(axis=0)
        per_ep_mean_B = B_arr[m].mean(axis=0)
        obs_diff, p_perm = paired_permutation_test(per_ep_mean_A, per_ep_mean_B, n_perm=args.n_perm, seed=0)
        ci_low, ci_high, boot_mean = bootstrap_ci_diff(per_ep_mean_A, per_ep_mean_B, n_boot=args.n_boot, seed=0)
        summary[m].update({"perm_obs": obs_diff, "perm_p": p_perm, "boot_ci": (ci_low, ci_high), "boot_mean": boot_mean})
        # effect size
        summary[m]["cohen_d"] = float(cohen_d_paired(np.array(A_mean_per_seed), np.array(B_mean_per_seed)))

    # dump summary to JSON and readable csv
    import json
    with open(os.path.join(args.out_dir, "summary_stats.json"), "w") as f:
        json.dump(summary, f, indent=2)
    # also print a short readable report
    report_lines = []
    for m in metrics:
        s = summary[m]
        report_lines.append(f"== Metric: {m} ==")
        report_lines.append(f" Method A ({args.methodA}): mean±std over seeds = {s['A_mean']:.4f} ± {s['A_std']:.4f}")
        report_lines.append(f" Method B ({args.methodB}): mean±std over seeds = {s['B_mean']:.4f} ± {s['B_std']:.4f}")
        if s["p_t"] is not None:
            report_lines.append(f" paired t-test p = {s['p_t']:.6f}")
        if s["p_w"] is not None:
            report_lines.append(f" Wilcoxon p = {s['p_w']:.6f}")
        report_lines.append(f" permutation test obs diff = {s['perm_obs']:.6f}, p = {s['perm_p']:.6f}")
        report_lines.append(f" bootstrap 95% CI for (A-B) = [{s['boot_ci'][0]:.4f}, {s['boot_ci'][1]:.4f}]")
        report_lines.append(f" Cohen's d (paired) = {s['cohen_d']:.4f}")
        report_lines.append("")
    report = "\n".join(report_lines)
    print(report)
    with open(os.path.join(args.out_dir, "report.txt"), "w") as f:
        f.write(report)
    print("Report saved to", args.out_dir)

if __name__ == "__main__":
    main()
