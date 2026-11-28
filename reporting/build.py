"""Generate publication-ready curves and reproducible benchmark tables."""

import argparse
import csv
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax
from scipy.stats import binomtest

from datasets_preprocessing.sources import DATASETS, DATASET_TITLES as TITLE
from experiments.baselines import BASELINES
from experiments.metrics import calibration


NAMES = {
    "dense": "Dense Signed-Lag KAN", "tiny_int8": "Tiny Signed-Lag KAN (INT8)",
    "tiny_logits": "Tiny · logit distillation", "tiny_xai": "Tiny · logit + attribution",
    "tiny_refined": "Tiny · wider motion and pose", "tiny_phase": "Tiny · pose in motion progress",
    "tiny_robust": "Tiny · stronger augmentation", "tiny_control": "Tiny · matched ablation reference",
    "tiny_kd_control": "Tiny · matched logit-only control",
    "tiny_supervised": "Tiny · labels only", "pose_only": "Pose only",
    "lag_only": "Signed lags only", "unsigned": "Unsigned lags", "clock_time": "Clock-time lags",
    "lag_mlp": "MLP on same lag features", "unconstrained_splines": "Unconstrained spline sharing",
    "unpruned_tiny": "Tiny · all event pairs", "energy_pruning": "Tiny · energy-based pruning",
    "tiny_articulated": "Tiny · shared hand-shape encoder",
    "tiny_dual_view": "Tiny · clock + motion-progress pose",
    "tiny_ptq": "Tiny · post-training INT8",
    **{f"baseline_{method}": name for method, (_, name) in BASELINES.items()},
}
PALETTE = {"lsa64": "#087F73", "libras_ufop": "#226CA4"}
INK, SUBTLE, GRID, PAPER = "#142336", "#506379", "#E0E7EF", "#FAFCFE"
ORANGE, BLUE, GREEN = "#BA5B2B", "#1A607F", "#0D7E6C"
COMPARISON = ("tiny_int8", *(f"baseline_{method}" for method in BASELINES))
ORDER = ("dense", "tiny_logits", "tiny_xai", "tiny_refined", "tiny_phase",
         "tiny_robust", "tiny_articulated", "tiny_dual_view", "tiny_ptq", "tiny_control", "tiny_kd_control", "tiny_supervised", "pose_only", "lag_only",
         "unsigned", "clock_time", "lag_mlp", "unconstrained_splines", "unpruned_tiny",
         "energy_pruning")


def label(name):
    return NAMES.get(name, name.replace("_", " "))


def configure():
    plt.rcParams.update({
        "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
        "axes.labelcolor": SUBTLE, "axes.edgecolor": GRID, "axes.titlecolor": INK,
        "axes.titlesize": 11, "axes.titleweight": "bold", "xtick.color": SUBTLE,
        "ytick.color": SUBTLE, "xtick.labelsize": 8.6, "ytick.labelsize": 8.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.7,
        "legend.frameon": False, "legend.fontsize": 8.4, "lines.linewidth": 2.1,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def save(figure, out, filename):
    for ext in ("png", "pdf", "svg"):
        figure.savefig(out / f"{filename}.{ext}", dpi=240, bbox_inches="tight", pad_inches=0.17)
    plt.close(figure)


def heading(fig, title, caption):
    fig.suptitle(title, x=0.055, y=0.965, ha="left", fontsize=18, fontweight="bold")
    caption_y = 0.965 - 0.44 / fig.get_figheight()
    fig.text(0.055, caption_y, caption, color=SUBTLE, fontsize=9.0, va="top")


def read(path):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else None


def compared_models(root, seed):
    data = {}
    for dataset in DATASETS:
        folder = root / "runs" / dataset / f"seed-{seed}"
        rows = {file.parent.name: read(file) for file in folder.glob("*/metrics.json")}
        deployed = read(root / "deployment" / dataset / "metrics.json")
        if deployed:
            rows["tiny_int8"] = deployed
        if rows:
            data[dataset] = rows
    return data


def learning(data, output):
    fig, axes = plt.subplots(2, len(data), figsize=(13.6, 6.4), squeeze=False)
    heading(fig, "Learning dynamics", "Validation trajectories use the saved epoch logs. Rings mark the selected checkpoints.")
    for col, (dataset, rows) in enumerate(data.items()):
        enhanced = next((key for key in ("tiny_int8", "tiny_paired_temporal", "tiny_dual_view",
                                        "tiny_articulated", "tiny_refined")
                         if key in rows and rows[key]["history"]), "tiny_refined")
        styles = {"dense": BLUE, "tiny_xai": GREEN, enhanced: ORANGE}
        for name, color in styles.items():
            if name not in rows:
                continue
            history = rows[name]["history"]
            if not history:
                continue
            epoch = np.array([r["epoch"] for r in history])
            for row, field in enumerate(("top1", "nll")):
                axis = axes[row, col]
                points = np.asarray([result[field] for result in history])
                axis.plot(epoch, points, color=color, alpha=0.26, linewidth=1.0)
                line = gaussian_filter1d(points, sigma=0.7) if len(points) > 4 else points
                legend = ("Paired-view student" if name == "tiny_paired_temporal"
                          else "Refined student" if name == enhanced else label(name))
                axis.plot(epoch, line, color=color, label=legend)
                chosen = rows[name]["best_epoch"]
                if chosen:
                    axis.plot(chosen, points[chosen - 1], marker="o", markerfacecolor=PAPER,
                              markeredgecolor=color, markersize=5.3, linewidth=0)
            axes[0, col].set_title(TITLE[dataset], loc="left")
            axes[0, col].yaxis.set_major_formatter(PercentFormatter(xmax=1))
            axes[1, col].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Validation top-1")
    axes[1, 0].set_ylabel("Validation NLL")
    axes[0, 0].legend(loc="lower right")
    fig.subplots_adjust(top=0.82, bottom=0.10, hspace=0.24, wspace=0.29)
    save(fig, output, "01_learning_dynamics")


def stress_curves(diagnostics, output):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    heading(fig, "Recognition under controlled perturbations",
            "Top-1 accuracy on fixed test clips. Ribbons show percentile clip-bootstrap intervals.")
    labels = {"pace": ("Nonuniform pace", "Warp strength"), "jitter": ("Landmark jitter", "Noise standard deviation"),
              "occlusion": ("Partial hand occlusion", "Fraction of sequence masked")}
    for axis, (kind, (title, xlabel)) in zip(axes, labels.items()):
        for dataset, record in diagnostics.items():
            rows = record["robustness"][kind]
            x = [r["severity"] for r in rows]
            y = [r["top1"] for r in rows]
            ci = np.array([r["ci95"] for r in rows])
            axis.plot(x, y, color=PALETTE[dataset], label=TITLE[dataset])
            axis.fill_between(x, *ci.T, color=PALETTE[dataset], alpha=0.12)
        axis.set_title(title, loc="left")
        axis.set_xlabel(xlabel)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0].set_ylabel("Accuracy")
    axes[-1].legend(loc="lower left")
    fig.subplots_adjust(top=0.75, bottom=0.16, wspace=0.33)
    save(fig, output, "02_perturbation_curves")


def pace_curves(diagnostics, output):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.55))
    heading(fig, "What changes when signing pace changes",
            "Solid lines use arc-length lags. Dashed lines show the elapsed-time control on the same clips.")
    for dataset, record in diagnostics.items():
        for key, style in (("robustness", "-"), ("clock_control_robustness", "--")):
            if key not in record:
                continue
            rows = record[key]["pace"]
            x = [r["severity"] for r in rows]
            for axis, attr in zip(axes, ("mean_lag_error", "prediction_agreement")):
                axis.plot(x, [r[attr] for r in rows], style, color=PALETTE[dataset],
                          alpha=0.95 if style == "-" else 0.7,
                          label=TITLE[dataset] if style == "-" else None)
    axes[0].set_title("Lag distribution drift", loc="left")
    axes[0].set_ylabel("Mean absolute bin change")
    axes[1].set_title("Prediction agreement", loc="left")
    axes[1].set_ylabel("Agreement with the unwarped prediction")
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0].legend()
    for axis in axes:
        axis.set_xlabel("Warp strength")
    fig.subplots_adjust(top=0.75, bottom=0.16, wspace=0.32)
    save(fig, output, "03_pace_dependence")


def explanation_curves(diagnostics, output):
    fig, axes = plt.subplots(1, len(diagnostics), figsize=(13.6, 4.9), squeeze=False)
    heading(fig, "Do the explanations identify decision evidence?",
            "Neutralization preserves lag magnitudes. Ribbons show clip-bootstrap intervals for the proposed ranking and random control.")
    for axis, (dataset, result) in zip(axes[0], diagnostics.items()):
        rows = result["xai"]["neutralization"]
        x = np.array([r["pairs"] for r in rows]) / max(1, rows[-1]["pairs"])
        for field, color, style, name in (
            ("ranked", ORANGE, "-", "Explanation-ranked"), ("random", BLUE, "--", "Random order")
        ):
            y = [r[field] for r in rows]
            ci = np.array([r[field + "_ci95"] for r in rows])
            axis.plot(x, y, style, color=color, label=name)
            axis.fill_between(x, *ci.T, alpha=0.13, color=color)
        for key, color, style, baseline in (("gradient", GREEN, "-.", "Local gradient"),
                                              ("activity", "#77658C", ":", "Motion mass")):
            if key in rows[0]:
                axis.plot(x, [r[key] for r in rows], style, color=color, label=baseline, alpha=0.86)
        axis.axhline(0, color=SUBTLE, linewidth=0.7, linestyle=":")
        axis.set_title(TITLE[dataset], loc="left")
        axis.set_xlabel("Event pairs neutralized")
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0, 0].set_ylabel("Mean decrease in chosen-versus-rival logit")
    handles, entries = axes[0, -1].get_legend_handles_labels()
    fig.legend(handles, entries, ncol=len(entries), loc="lower center", bbox_to_anchor=(0.53, 0.04))
    fig.subplots_adjust(top=0.75, bottom=0.22, wspace=0.35)
    save(fig, output, "04_explanation_faithfulness")


def evidence_curves(diagnostics, output):
    examples = [(dataset, row["xai"]["example"]) for dataset, row in diagnostics.items()
                if row["xai"].get("example")]
    if not examples:
        return
    fig, axes = plt.subplots(2, len(examples), figsize=(13.6, 6.2), squeeze=False)
    heading(fig, "Inside a decision", "Measured lag mass and exact signed contributions for high-impact event pairs.")
    for col, (dataset, example) in enumerate(examples):
        top, bottom = axes[:, col]
        x = np.asarray(example["lag"])
        mass = np.asarray(example["lag_mass"])
        a = np.asarray(example["attribution"])
        top.plot(x, mass, color=PALETTE[dataset])
        top.fill_between(x, 0, mass, color=PALETTE[dataset], alpha=0.12)
        bottom.plot(x, a, color=ORANGE)
        bottom.fill_between(x, 0, a, where=(a >= 0), color=ORANGE, alpha=0.23, interpolate=True)
        bottom.fill_between(x, 0, a, where=(a < 0), color=BLUE, alpha=0.22, interpolate=True)
        for axis in (top, bottom):
            axis.axvline(0, color=SUBTLE, linewidth=0.8, linestyle=":")
            axis.set_xlim(-1, 1)
        top.set_title(f"{TITLE[dataset]}  ·  {example['chosen']} / {example['foil']}", loc="left")
        bottom.set_xlabel("Signed lag in motion progress")
        bottom.text(0, -0.27, example["pair"].replace(" → ", "\n→ "), transform=bottom.transAxes,
                    size=7.5, color=SUBTLE)
    axes[0, 0].set_ylabel("Event-pair mass")
    axes[1, 0].set_ylabel("Contribution to logit margin")
    fig.subplots_adjust(top=0.79, bottom=0.21, hspace=0.23, wspace=0.34)
    save(fig, output, "05_signed_lag_evidence")


def numerical_explanation_curve(diagnostics, output):
    fig, ax = plt.subplots(figsize=(8.7, 4.7))
    heading(fig, "Convergence of numerical attribution",
            "Endpoint gradients and trapezoidal path integration are compared with the exact spline decomposition.")
    for dataset, record in diagnostics.items():
        errors = record["xai"].get("mean_l1_numerical_attribution_error")
        if errors:
            steps = sorted(int(step) for step in errors)
            ax.plot(steps, [errors[str(step)] for step in steps], color=PALETTE[dataset],
                    label=TITLE[dataset], marker="o", markersize=4)
    ax.set_xticks([1, 4, 16, 32])
    ax.set(xlabel="Numerical integration intervals (1 = endpoint gradient)",
           ylabel="Mean absolute attribution error per clip", xscale="log", yscale="log")
    ax.set_xticks([1, 4, 16, 32], labels=["1", "4", "16", "32"])
    ax.legend()
    fig.subplots_adjust(top=0.74, bottom=0.17, left=0.14, right=0.95)
    save(fig, output, "09_numerical_attribution")


def order_probe_figure(record, output):
    fig, axes = plt.subplots(1, 2, figsize=(12.3, 4.5))
    heading(fig, "A controlled check on order and pace",
            "Synthetic paths with identical endpoints and total per-channel movement. The empirical benchmarks use real recordings.")
    x = np.asarray(record["offsets"])
    a = np.asarray(record["first_then_second"])
    b = np.asarray(record["second_then_first"])
    axes[0].plot(x, a, color=ORANGE, label="First event, then second")
    axes[0].plot(x, b, color=BLUE, linestyle="--", label="Second event, then first")
    axes[0].axvline(0, color=SUBTLE, linestyle=":", linewidth=1)
    axes[0].set(title="Signed lag profiles", xlabel="Signed lag", ylabel="Event-pair mass")
    axes[0].legend()
    axes[1].plot(x, np.cumsum(a), color=ORANGE)
    axes[1].plot(x, np.cumsum(b), color=BLUE, linestyle="--")
    axes[1].set(title="Cumulative lag mass", xlabel="Signed lag", ylabel="Cumulative weighted mass")
    fig.subplots_adjust(top=0.74, bottom=0.17, wspace=0.29)
    save(fig, output, "08_controlled_order_probe")


def predictions(root, dataset, seed, model):
    path = root / "runs" / dataset / f"seed-{seed}" / model / "predictions.npz"
    deployment = root / "deployment" / dataset / "predictions.npz"
    if model == "tiny_int8" and deployment.exists():
        path = deployment
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as parcel:
        if "logits" not in parcel:
            return None
        names = ("logits", "labels", "foils", "indices", "validation_temperature")
        result = {key: parcel[key] for key in names}
        if "decisions" in parcel:
            result["decisions"] = parcel["decisions"]
        return result


def decision_curves(root, data, seed, output):
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.8))
    heading(fig, "Decision quality across operating points",
            "Selected INT8 models on test data. Calibration temperatures were fit on validation.")
    for dataset in data:
        bundle = predictions(root, dataset, seed, "tiny_int8")
        if bundle is None:
            continue
        scores = bundle["logits"].astype(np.float32)
        labels = bundle["labels"]
        prob = softmax(scores / float(bundle["validation_temperature"]), axis=-1)
        choices = bundle["decisions"] if "decisions" in bundle else prob.argmax(1)
        correct = choices == labels
        order = np.argsort(-prob.max(1), kind="stable")
        axes[0].plot(np.arange(1, len(labels) + 1) / len(labels),
                     1 - np.cumsum(correct[order]) / np.arange(1, len(labels) + 1),
                     label=TITLE[dataset], color=PALETTE[dataset])
        _, confidence, accuracy, count = calibration(prob, labels, bins=12)
        axes[1].plot(confidence[count > 0], accuracy[count > 0], color=PALETTE[dataset])
        rank = (scores > scores[np.arange(len(labels)), labels, None]).sum(1) + 1
        k = np.arange(1, 21)
        axes[2].plot(k, [np.mean(rank <= up) for up in k], color=PALETTE[dataset])
    axes[0].legend()
    axes[0].set_title("Selective risk", loc="left")
    axes[0].set(xlabel="Coverage retained", ylabel="Error rate")
    axes[1].set_title("Reliability", loc="left")
    axes[1].set(xlabel="Mean calibrated confidence", ylabel="Empirical accuracy")
    axes[1].plot([0, 1], [0, 1], color=SUBTLE, linestyle=":", linewidth=1)
    axes[2].set_title("Cumulative recognition", loc="left")
    axes[2].set(xlabel="Candidates returned", ylabel="Top-k accuracy")
    axes[0].xaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[1].xaxis.set_major_formatter(PercentFormatter(xmax=1))
    for axis in axes:
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    fig.subplots_adjust(top=0.76, bottom=0.15, wspace=0.34)
    save(fig, output, "06_decision_quality")


def footprint_curves(data, output):
    fig, axes = plt.subplots(1, len(data), figsize=(13.6, 4.55), squeeze=False)
    heading(fig, "Recognition versus stored model size",
            "Connected points are measured model artifacts. The shaded band marks the selected INT8 model’s accuracy interval.")
    for axis, (dataset, rows) in zip(axes[0], data.items()):
        entries = [(name, rows[name]) for name in ("dense", "tiny_xai", "tiny_refined", "tiny_int8")
                   if name in rows and rows[name]["checkpoint_bytes"]]
        entries.sort(key=lambda item: item[1]["checkpoint_bytes"])
        axis.plot([r["checkpoint_bytes"] / 1024 for _, r in entries],
                  [r["test"]["top1"] for _, r in entries],
                  color=PALETTE[dataset], marker="o", markersize=4)
        if "tiny_int8" in rows:
            ci = rows["tiny_int8"]["test"]["top1_ci95"]
            axis.axhspan(*ci, color=PALETTE[dataset], alpha=0.10)
        for name, row in entries:
            text = {"tiny_int8": "INT8", "tiny_xai": "Compact", "tiny_refined": "Wider", "dense": "Dense"}[name]
            axis.annotate(text, (row["checkpoint_bytes"] / 1024, row["test"]["top1"]),
                          xytext=(1, 7), textcoords="offset points", size=8, color=SUBTLE)
        axis.set_xscale("log")
        axis.set_xlabel("Checkpoint size in KiB")
        axis.set_title(TITLE[dataset], loc="left")
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0, 0].set_ylabel("Test top-1")
    fig.subplots_adjust(top=0.74, bottom=0.17, wspace=0.34)
    save(fig, output, "07_storage_accuracy")


def tex_escape(value):
    return str(value).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def render_table(rows, columns, path):
    headers = [title for key, title in columns]
    keys = [key for key, _ in columns]
    with path.with_suffix(".csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows([[row.get(key, "") for key in keys] for row in rows])
    cells = [[str(row.get(key, "—")) for key in keys] for row in rows]
    with path.with_suffix(".md").open("w", encoding="utf8") as stream:
        stream.write("| " + " | ".join(headers) + " |\n")
        stream.write("|" + "|".join(["---"] * len(headers)) + "|\n")
        for row in cells:
            stream.write("| " + " | ".join(row) + " |\n")
    tex_break = " " + chr(92) * 2 + "\n"
    with path.with_suffix(".tex").open("w", encoding="utf8") as stream:
        stream.write(r"\begin{tabular}{" + "l" + "r" * (len(headers) - 1) + "}\n")
        stream.write(r"\toprule" + "\n")
        stream.write(" & ".join(map(tex_escape, headers)) + tex_break + r"\midrule" + "\n")
        for row in cells:
            stream.write(" & ".join(map(tex_escape, row)) + tex_break)
        stream.write(r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")
    displayed = "".join("<tr>" + "".join("<td>" + escape(x) + "</td>" for x in row) + "</tr>"
                        for row in cells)
    captions = "".join(f"<th>{escape(h)}</th>" for h in headers)
    return f"<div class='scroll'><table><thead><tr>{captions}</tr></thead><tbody>{displayed}</tbody></table></div>"


def fmt_percent(p):
    return f"{100 * p:.2f}%"


def baseline_accuracy(data, output):
    methods = [name for name in reversed(COMPARISON)
               if any(name in rows and rows[name]["test"] for rows in data.values())]
    if not methods:
        return
    fig, axes = plt.subplots(1, len(data), figsize=(12.6, 5.2), sharex=True, sharey=True, squeeze=False)
    heading(fig, "Accuracy on held-out signers", "Points show test top-1 accuracy with 95% clip-bootstrap intervals.")
    for axis, (dataset, rows) in zip(axes[0], data.items()):
        for position, name in enumerate(methods):
            if name not in rows or rows[name]["test"] is None:
                continue
            test = rows[name]["test"]
            score = test["top1"]
            low, high = test["top1_ci95"]
            color = PALETTE[dataset] if name == "tiny_int8" else SUBTLE
            axis.errorbar(score, position, xerr=[[score - low], [high - score]], fmt="o",
                          color=color, markersize=6 if name == "tiny_int8" else 4, capsize=3)
        axis.set_title(TITLE[dataset], loc="left")
        axis.set_xlabel("Test top-1 accuracy")
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    axes[0, 0].set_yticks(range(len(methods)), [label(name) for name in methods])
    fig.subplots_adjust(left=0.25, top=0.79, bottom=0.14, wspace=0.1)
    save(fig, output, "10_baseline_accuracy")


def paired_baseline(root, dataset, seed, metrics, compact):
    baselines = [name for name in COMPARISON if name != "tiny_int8"
                 and name in metrics and metrics[name].get("test")]
    if compact is None or not baselines:
        return None
    name = max(baselines, key=lambda candidate: metrics[candidate]["test"]["top1"])
    record = root / "runs" / dataset / f"seed-{seed}" / name / "predictions.npz"
    if not record.is_file():
        return None
    labels = compact["labels"]
    with np.load(record, allow_pickle=False) as rival:
        if not (np.array_equal(compact["indices"], rival["indices"])
                and np.array_equal(labels, rival["labels"])):
            raise ValueError(f"Paired evaluation requires identical test clips for {dataset}.")
        rival_decisions = rival["decisions"] if "decisions" in rival else rival["logits"].argmax(1)
    own_decisions = compact["decisions"] if "decisions" in compact else compact["logits"].argmax(1)
    ours, theirs = own_decisions == labels, rival_decisions == labels
    only_us = int((ours & ~theirs).sum())
    only_rival = int((theirs & ~ours).sum())
    p = binomtest(only_us, only_us + only_rival).pvalue if only_us + only_rival else 1.0
    return {
        "dataset": TITLE[dataset], "baseline": label(name), "clips": len(labels),
        "ours": fmt_percent(ours.mean()), "theirs": fmt_percent(theirs.mean()),
        "gap": f"{100 * (only_us - only_rival) / len(labels):+.2f}",
        "only_us": only_us, "only_rival": only_rival, "p": f"{p:.4f}",
    }


def tables(root, data, diagnostics, cache, out, seed):
    dataset_rows, head, ablation, deployment, xai, significance, signers, repeat_rows, stresses = (
        [] for _ in range(9)
    )
    strongest = []
    summary_path = out / "common_foil_accuracy.json"
    saved_foils = read(summary_path) or {}
    common_foils = {dataset: saved_foils.get(dataset, {}) for dataset in data}
    for dataset, metrics in data.items():
        meta = read(cache / dataset / "metadata.json")
        saved_meta = read(out / f"{dataset}_coverage.json")
        if meta is None and saved_meta is not None:
            meta = saved_meta
        common_foils.setdefault(dataset, {})
        replications = read(root / "repeats" / dataset / "summary.json")
        if replications:
            for record in replications["seeds"]:
                repeat_rows.append({
                    "dataset": TITLE[dataset], "student": label(replications["development_model"]),
                    "seed": record["seed"], "epochs": replications["epochs"],
                    "val": fmt_percent(record["val_top1"]), "top1": fmt_percent(record["top1"]),
                    "top5": fmt_percent(record["top5"]),
                })
        if meta is not None:
            dataset_rows.append({
                "dataset": TITLE[dataset], "classes": len(meta["labels"]),
                "train": f"{meta['counts']['train']:,}", "val": f"{meta['counts']['val']:,}",
                "test": f"{meta['counts']['test']:,}", "overlap": meta["group_overlap"]["train/test"],
            })
            source = out / f"{dataset}_coverage.json"
            summary = {k: meta[k] for k in ("dataset", "counts", "labels", "group_overlap", "groups")}
            if "records" in meta:
                summary["test_signers"] = {
                    str(i): meta["records"][i]["group"] for i in meta["indices"]["test"]
                }
            elif "test_signers" in meta:
                summary["test_signers"] = meta["test_signers"]
            source.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
        dense_pred = predictions(root, dataset, seed, "dense")
        compact = predictions(root, dataset, seed, "tiny_int8")
        comparison = paired_baseline(root, dataset, seed, metrics, compact)
        if comparison is not None:
            strongest.append(comparison)
        if meta and compact is not None:
            if "records" in meta:
                groups = np.asarray([meta["records"][i]["group"] for i in compact["indices"]])
            else:
                groups = np.asarray([meta["test_signers"][str(i)] for i in compact["indices"]])
            decisions = compact["decisions"] if "decisions" in compact else compact["logits"].argmax(1)
            correct = decisions == compact["labels"]
            for group in np.unique(groups):
                mask = groups == group
                signers.append({"dataset": TITLE[dataset], "group": group, "n": int(mask.sum()),
                                "accuracy": fmt_percent(correct[mask].mean())})
        for name in (*COMPARISON, *ORDER):
            if name not in metrics:
                continue
            row = metrics[name]
            t = row["test"]
            packed = predictions(root, dataset, seed, name)
            foil_acc = common_foils[dataset].get(name)
            if (packed is not None and dense_pred is not None
                    and np.array_equal(packed["indices"], dense_pred["indices"])):
                labels = packed["labels"]
                logits = packed["logits"]
                one = logits[np.arange(len(labels)), labels]
                two = logits[np.arange(len(labels)), dense_pred["foils"][labels]]
                foil_acc = float((one > two).mean() + 0.5 * (one == two).mean())
                common_foils[dataset][name] = foil_acc
            row_data = {
                "dataset": TITLE[dataset], "model": label(name), "top1": fmt_percent(t["top1"]),
                "top5": fmt_percent(t["top5"]), "macro_f1": fmt_percent(t["macro_f1"]),
                "foil": fmt_percent(foil_acc) if foil_acc is not None else "—",
                "parameters": f"{row['parameters']:,}",
                "size": f"{row['checkpoint_bytes']/1024:.1f}" if row["checkpoint_bytes"] else "—",
                "val": fmt_percent(row["validation"]["top1"]),
                "ci": f"{100*t['top1_ci95'][0]:.1f}–{100*t['top1_ci95'][1]:.1f}%",
                "ece": fmt_percent(t["ece"]), "epochs": len(row["history"]) or "—",
            }
            if name in COMPARISON:
                head.append(row_data)
            else:
                ablation.append(row_data)
        if compact is not None and dense_pred is not None:
            y = compact["labels"]
            pred = compact["decisions"] if "decisions" in compact else compact["logits"].argmax(1)
            dense = dense_pred["decisions"] if "decisions" in dense_pred else dense_pred["logits"].argmax(1)
            better = int(((pred == y) & (dense != y)).sum())
            weaker = int(((pred != y) & (dense == y)).sum())
            p = binomtest(better, better + weaker, 0.5).pvalue if better + weaker else 1.0
            significance.append({"dataset": TITLE[dataset], "onlytiny": better, "onlydense": weaker,
                                 "p": f"{p:.4f}"})
        if dataset in diagnostics:
            d = diagnostics[dataset]
            f = d["footprint"]
            deployment.append({"dataset": TITLE[dataset], "p50": f"{f['forward_p50_ms']:.3f}",
                               "p95": f"{f['forward_p95_ms']:.3f}",
                               "explain": f"{f['explain_p50_ms']:.3f}",
                               "rss": f"{f['process_peak_rss_kib'] / 1024:.1f}",
                               "threads": f["threads"]})
            for perturbation, rows in d["robustness"].items():
                for result in rows:
                    stresses.append({"dataset": TITLE[dataset], "condition": perturbation,
                                     "n": d["n"], "severity": f"{result['severity']:.3f}",
                                     "top1": fmt_percent(result["top1"]),
                                     "agreement": fmt_percent(result["prediction_agreement"]),
                                     "lag": f"{result['mean_lag_error']:.5f}"})
            x = d["xai"]
            xai.append({"dataset": TITLE[dataset], "n": x["n"],
                        "residual": f"{x['max_completeness_residual']:.2e}",
                        "order": f"{x['mean_absolute_order_effect']:.4f}",
                        "spacing": f"{x['mean_absolute_spacing_effect']:.4f}",
                        "coverage": fmt_percent(x["teacher_absolute_order_mass_retained"]),
                        "top": fmt_percent(x["teacher_top_pair_agreement_on_retained"])})
    summary_path.write_text(json.dumps(common_foils, indent=2), encoding="utf8")
    score_cols = [("dataset", "Dataset"), ("model", "Configuration"), ("top1", "Top-1"),
                  ("top5", "Top-5"), ("macro_f1", "Macro F1"), ("foil", "Paired foil"),
                  ("parameters", "Parameters"), ("size", "KiB")]
    return {
        "Dataset coverage": render_table(dataset_rows, [
            ("dataset", "Dataset"), ("classes", "Glosses"), ("train", "Train"), ("val", "Validation"),
            ("test", "Test"), ("overlap", "Train/test signer overlap")], out / "dataset_coverage"),
        "Recognition and baseline comparisons": render_table(
            head, score_cols + [("ci", "Top-1 95% interval")], out / "recognition_main"),
        "Paired comparison with the strongest baseline": render_table(strongest, [
            ("dataset", "Dataset"), ("baseline", "Baseline"), ("clips", "Test clips"),
            ("ours", "INT8 top-1"), ("theirs", "Baseline top-1"), ("gap", "Gap in percentage points"),
            ("only_us", "Correct only in INT8"), ("only_rival", "Correct only in baseline"),
            ("p", "Exact McNemar p"),
        ], out / "strongest_baseline"),
        "Ablations": render_table(ablation, score_cols + [("val", "Val. top-1"), ("epochs", "Epochs"),
                                            ("ece", "Calibrated ECE")], out / "recognition_ablations"),
        "Explanation diagnostics": render_table(xai, [
            ("dataset", "Dataset"), ("n", "Clips"), ("residual", "Max closure error"),
            ("order", "Mean |order effect|"), ("spacing", "Mean |spacing effect|"),
            ("coverage", "Teacher evidence retained"), ("top", "Top-pair agreement"),
        ], out / "explanation_diagnostics"),
        "Deployment timings": render_table(deployment, [
            ("dataset", "Dataset"), ("p50", "Forward p50 ms"), ("p95", "Forward p95 ms"),
            ("explain", "Explanation p50 ms"), ("rss", "Process peak RSS MiB"), ("threads", "CPU threads"),
        ], out / "deployment"),
        "Perturbation measurements": render_table(stresses, [
            ("dataset", "Dataset"), ("condition", "Condition"), ("n", "Clips"),
            ("severity", "Severity"), ("top1", "Top-1"), ("agreement", "Prediction agreement"),
            ("lag", "Mean lag drift"),
        ], out / "perturbation_measurements"),
        "Paired disagreement": render_table(significance, [
            ("dataset", "Dataset"), ("onlytiny", "Correct only in INT8"), ("onlydense", "Correct only in dense"),
            ("p", "Exact McNemar p"),
        ], out / "paired_disagreement"),
        "Student repetitions": render_table(repeat_rows, [
            ("dataset", "Dataset"), ("student", "Configuration"), ("seed", "Seed"),
            ("epochs", "Epoch cap"), ("val", "Validation top-1"),
            ("top1", "Test top-1"), ("top5", "Test top-5")
        ], out / "student_repetitions"),
        "Per-signer results": render_table(signers, [
            ("dataset", "Dataset"), ("group", "Signer ID"), ("n", "Test clips"), ("accuracy", "Top-1")
        ], out / "per_signer"),
    }


CSS = """
:root{--ink:#142336;--muted:#506379;--line:#dee8f2;--accent:#087f73}
*{box-sizing:border-box}body{margin:0;background:#fafcfe;color:var(--ink);font:15px/1.65 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:56px 24px 72px}h1{font-size:clamp(2.2rem,5vw,4rem);line-height:1.02;max-width:900px;letter-spacing:-.055em;margin:0 0 20px}
h2{font-size:1.5rem;letter-spacing:-.025em;margin:46px 0 13px}p{color:var(--muted);max-width:76ch}
.hero{border-bottom:1px solid var(--line);padding-bottom:15px}.summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:12px;margin:28px 0}
.card{background:white;border:1px solid var(--line);padding:14px 17px;border-radius:12px}.card strong{font-size:1.7rem;display:block;color:var(--accent)}
.scroll{overflow:auto}table{border-collapse:collapse;min-width:740px;width:100%;font-size:.88rem;background:#fff}th,td{text-align:right;padding:9px 12px;border-bottom:1px solid var(--line)}
th{background:#eaf2f5;font-weight:650;white-space:nowrap}td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}tbody tr:nth-child(2n){background:#f8fbfe}
figure{margin:28px 0;background:#fff;border:1px solid var(--line);border-radius:12px;padding:14px}figure img{width:100%;display:block}figcaption{font-size:.85rem;color:var(--muted);margin:7px 0 0}details{margin:12px 0}a{color:var(--accent)}summary{cursor:pointer;color:var(--accent);font-weight:650}
"""


def html_report(root, data, tables_html, figure_dir, seed):
    cards = ""
    sections = []
    for dataset, rows in data.items():
        if "tiny_int8" not in rows:
            continue
        row = rows["tiny_int8"]
        cards += (f"<div class='card'>{TITLE[dataset]}<strong>{fmt_percent(row['test']['top1'])}</strong>"
                  f"Top-1 · {row['test']['n']:,} test clips</div>")
    for title, table in tables_html.items():
        if title in ("Ablations", "Per-signer results", "Perturbation measurements"):
            sections.append(f"<h2>{title}</h2><details><summary>Expand table</summary>{table}</details>")
        else:
            sections.append(f"<h2>{title}</h2>{table}")
    figures = []
    for img in sorted(figure_dir.glob("*.png")):
        stem = img.stem.replace("_", " ")[3:].capitalize()
        figures.append(f"<figure><img src='figures/{img.name}' alt='{escape(stem)}'>"
                       f"<figcaption>{escape(stem)} · <a href='figures/{img.stem}.pdf'>Vector PDF</a> · "
                       f"<a href='figures/{img.stem}.svg'>Editable SVG</a></figcaption></figure>")
    report = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Tiny Signed-Lag KAN · evaluation</title><style>{CSS}</style></head><body><main>
<div class="hero"><h1>Tiny Signed-Lag KAN</h1><p>Isolated sign recognition from landmarks, weight-only INT8 deployment, and exact contrastive decompositions of the signed-lag margin.</p></div>
<div class="summary">{cards}</div>
<p>Primary seed {seed}. Both datasets use signer-disjoint training, validation, and test partitions. The neural baselines take the same prepared landmarks and use FP32 checkpoints. The RBF-SVM uses pooled pose and signed-lag features from those landmarks. The student uses weight-only INT8 checkpoints. All checkpoint and hyperparameter choices use validation. Paired alternatives come from the dense model’s validation predictions.</p>
{''.join(sections)}<h2>Evaluation curves</h2>{''.join(figures)}
<p>Intervals resample clips, and may understate uncertainty across signers. Process RSS includes the Python runtime. Model storage is the exact serialized artifact size. The explanation tests edit the internal lag evidence. Their measured effects concern the trained model.</p>
</main></body></html>"""
    (root / "index.html").write_text(report, encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--cache", type=Path, default=Path("data/prepared"))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    data = compared_models(args.results, args.seed)
    if not data:
        parser.error("No completed experiments found.")
    configure()
    figs = args.results / "figures"
    tabs = args.results / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)
    diagnostics = {
        name: payload for name in data
        if (payload := read(args.results / "diagnostics" / name / f"seed-{args.seed}" / "diagnostics.json"))
    }
    learning(data, figs)
    decision_curves(args.results, data, args.seed, figs)
    footprint_curves(data, figs)
    baseline_accuracy(data, figs)
    if diagnostics:
        stress_curves(diagnostics, figs)
        pace_curves(diagnostics, figs)
        explanation_curves(diagnostics, figs)
        evidence_curves(diagnostics, figs)
        if any("mean_l1_numerical_attribution_error" in row["xai"] for row in diagnostics.values()):
            numerical_explanation_curve(diagnostics, figs)
    probe = read(args.results / "synthetic_order_probe.json")
    if probe:
        order_probe_figure(probe, figs)
    report_tables = tables(args.results, data, diagnostics, args.cache, tabs, args.seed)
    html_report(args.results, data, report_tables, figs, args.seed)
    print(f"Generated {len(list(figs.glob('*.png')))} curve figures and tables in {args.results}.")


if __name__ == "__main__":
    main()
