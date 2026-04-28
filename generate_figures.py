#!/usr/bin/env python3
"""
Generate ATSM presentation figures from training logs.
Produces:
  1. learning_curves_1k.png  — Sharpe over iters, all 3 conditions, 1k runs
  2. learning_curves_5k.png  — Sharpe over iters, all 3 conditions, 5k runs
  3. results_comparison.png  — Bar chart comparing final Sharpe 1k vs 5k
  4. zpd_collapse.png        — PPO Teacher with vs without ZPD fix (5k)
"""

import re
import os
import numpy as np
import matplotlib.pyplot as plt

LOG_DIR = "logs"
OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

# 5k logs all got appended together due to tee -a
# Split by timestamp boundaries
LOGS_5K = {
    "ppo_5k":        ("mac_full_5k_rollback.log", None, None),
    "no_teacher_5k": ("ablation_no_teacher_5k.log", None, None),
    "random_5k":     ("ablation_random_teacher_5k.log", None, None),
}

COLORS = {
    "PPO Teacher":    "#1f77b4",
    "No Teacher":     "#ff7f0e",
    "Random Teacher": "#d62728",
    "PPO (no fix)":   "#9467bd",
}

def parse_log_simple(path, max_iter=None):
    iters, sharpes = [], []
    pattern = re.compile(r"Outer iter\s+(\d+)/\d+\s+\|\s+sharpe=([-\d.]+)")
    with open(path, "r", errors="ignore") as f:
        for line in f:
            m = pattern.search(line)
            if m:
                it = int(m.group(1))
                sh = float(m.group(2))
                if max_iter is None or it <= max_iter:
                    iters.append(it)
                    sharpes.append(sh)
    return np.array(iters), np.array(sharpes)

def parse_log_windowed(path, time_start, time_end):
    """Parse log lines between two timestamp boundaries."""
    iters, sharpes = [], []
    iter_pattern = re.compile(r"Outer iter\s+(\d+)/\d+\s+\|\s+sharpe=([-\d.]+)")
    time_pattern = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
    in_window = (time_start is None)
    with open(path, "r", errors="ignore") as f:
        for line in f:
            tm = time_pattern.match(line)
            if tm:
                ts = tm.group(1)
                if time_start and ts >= time_start:
                    in_window = True
                if time_end and ts >= time_end:
                    in_window = False
            if in_window:
                m = iter_pattern.search(line)
                if m:
                    iters.append(int(m.group(1)))
                    sharpes.append(float(m.group(2)))
    return np.array(iters), np.array(sharpes)

def smooth(y, window=50):
    if len(y) < window:
        return y
    return np.convolve(y, np.ones(window)/window, mode="same")

def apply_style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

def plot_1k():
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, fname, ls in [
        ("PPO Teacher",    "mac_full.log",                   "-"),
        ("No Teacher",     "ablation_no_teacher_fixed.log",  "--"),
        ("Random Teacher", "ablation_random_teacher.log",    ":"),
    ]:
        path = os.path.join(LOG_DIR, fname)
        if not os.path.exists(path):
            print(f"Missing: {path}"); continue
        iters, sharpes = parse_log_simple(path, max_iter=1000)
        if len(iters) == 0: continue
        ax.plot(iters, smooth(sharpes, 30), color=COLORS[label],
                linestyle=ls, linewidth=2, label=label, alpha=0.9)
    apply_style(ax, "Learning Curves — 1000 Iterations (Mac CPU, seed=42)",
                "Outer Iteration", "Sharpe Ratio (smoothed)")
    ax.set_xlim(0, 1000)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "learning_curves_1k.png")
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved: {out}")

def plot_5k():
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, key, ls in [
        ("PPO Teacher",    "ppo_5k",        "-"),
        ("No Teacher",     "no_teacher_5k", "--"),
        ("Random Teacher", "random_5k",     ":"),
    ]:
        fname, t_start, t_end = LOGS_5K[key]
        path = os.path.join(LOG_DIR, fname)
        if not os.path.exists(path):
            print(f"Missing: {path}"); continue
        iters, sharpes = parse_log_windowed(path, t_start, t_end)
        if len(iters) == 0:
            print(f"No data for {label}"); continue
        print(f"{label}: {len(iters)} points, iter range {iters.min()}-{iters.max()}")
        ax.plot(iters, smooth(sharpes, 100), color=COLORS[label],
                linestyle=ls, linewidth=2, label=label, alpha=0.9)
    apply_style(ax, "Learning Curves — 5000 Iterations (ZPD Fix, Mac CPU, seed=42)",
                "Outer Iteration", "Sharpe Ratio (smoothed)")
    ax.set_xlim(0, 5000)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "learning_curves_5k.png")
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved: {out}")

def plot_comparison():
    conditions = ["Random Teacher", "No Teacher", "PPO Teacher"]
    sharpe_1k = [-0.237, +0.453, +0.597]
    sharpe_5k = [-0.171, +0.609, +1.154]
    x = np.arange(len(conditions))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [COLORS["Random Teacher"], COLORS["No Teacher"], COLORS["PPO Teacher"]]
    bars1 = ax.bar(x - width/2, sharpe_1k, width, label="1k iters", color=colors, alpha=0.5)
    bars2 = ax.bar(x + width/2, sharpe_5k, width, label="5k iters (ZPD fix)", color=colors, alpha=1.0)
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2,
                h + (0.02 if h >= 0 else -0.07),
                f"{h:+.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=12)
    apply_style(ax, "Final Sharpe Ratio — 1k vs 5k Iterations",
                "", "Final Sharpe (last 100 iters)")
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "results_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved: {out}")

def plot_zpd_collapse():
    fig, ax = plt.subplots(figsize=(9, 5))
    path_broken = os.path.join(LOG_DIR, "mac_full_5k.log")
    if os.path.exists(path_broken):
        iters, sharpes = parse_log_simple(path_broken, max_iter=5000)
        if len(iters) > 0:
            ax.plot(iters, smooth(sharpes, 30), color=COLORS["PPO (no fix)"],
                    linestyle="--", linewidth=2, label="PPO Teacher (original — collapses)", alpha=0.9)
    fname, t_start, t_end = LOGS_5K["ppo_5k"]
    path_fixed = os.path.join(LOG_DIR, fname)
    if os.path.exists(path_fixed):
        iters, sharpes = parse_log_windowed(path_fixed, t_start, t_end)
        if len(iters) > 0:
            ax.plot(iters, smooth(sharpes, 100), color=COLORS["PPO Teacher"],
                    linestyle="-", linewidth=2, label="PPO Teacher (ZPD fix)", alpha=0.9)
    apply_style(ax, "ZPD Fix: Preventing Training Collapse",
                "Outer Iteration", "Sharpe Ratio (smoothed)")
    ax.set_xlim(0, 5000)
    plt.tight_layout()
    out = os.path.join(OUT_DIR, "zpd_collapse.png")
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved: {out}")

if __name__ == "__main__":
    print("Generating figures...")
    plot_1k()
    plot_5k()
    plot_comparison()
    plot_zpd_collapse()
    print(f"\nAll figures saved to ./{OUT_DIR}/")
