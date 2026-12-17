"""End-to-end experiment: generate scenes, train the MLP, evaluate, plot.

Split is by synthetic glacier scene (no pixel from a test scene is ever
seen in training).  Writes results/results.json and docs/images/*.png
from the actual run.  All data is synthetic and seeded.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import baseline, features as feat, metrics, postprocess  # noqa: E402
from src.model import MLPClassifier  # noqa: E402
from src.scene import generate_dataset, generate_scene  # noqa: E402

SEED = 20261217
SIZE = 128
LOOKS = 4.0
TRAIN_SEEDS = list(range(1000, 1028))   # 28 scenes
VAL_SEEDS = list(range(2000, 2008))     # 8 scenes
TEST_SEEDS = list(range(3000, 3016))    # 16 scenes


def pooled(prob_or_masks, masks, threshold=None):
    tp = fp = fn = 0
    for item, mask in zip(prob_or_masks, masks):
        pred = item >= threshold if threshold is not None else item
        c = metrics.dice_iou_precision_recall(pred, mask)
        tp += c["tp"]; fp += c["fp"]; fn += c["fn"]
    dice = 2 * tp / max(2 * tp + fp + fn, 1)
    return {"dice": float(dice), "iou": float(tp / max(tp + fp + fn, 1)),
            "precision": float(tp / max(tp + fp, 1)),
            "recall": float(tp / max(tp + fn, 1))}


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    print("Generating scenes (split by scene) ...")
    train_scenes = generate_dataset(TRAIN_SEEDS, size=SIZE, looks=LOOKS)
    val_scenes = generate_dataset(VAL_SEEDS, size=SIZE, looks=LOOKS)
    test_scenes = generate_dataset(TEST_SEEDS, size=SIZE, looks=LOOKS)

    print("Extracting features ...")
    train_feats = [feat.extract_features(s.intensity, LOOKS) for s in train_scenes]
    val_feats = [feat.extract_features(s.intensity, LOOKS) for s in val_scenes]
    test_feats = [feat.extract_features(s.intensity, LOOKS) for s in test_scenes]

    xs, ys = [], []
    for f, s in zip(train_feats, train_scenes):
        x, y = feat.sample_pixels(f, s.crevasse_mask, rng, n_pos=900, n_neg=2700)
        xs.append(x); ys.append(y)
    x_train = np.concatenate(xs)
    y_train = np.concatenate(ys)
    print(f"Training pixels: {len(x_train)}  positive rate {y_train.mean():.3f}")

    model = MLPClassifier(n_features=x_train.shape[1], hidden=(64, 32),
                          seed=SEED, lr=3e-3)
    model.fit(x_train, y_train, epochs=60, batch_size=512, seed=SEED)
    print(f"Final train loss {model.history[-1]['loss']:.4f}")

    val_probs = [model.predict_image(f) for f in val_feats]
    threshold, val_dice = metrics.best_threshold_dice(
        val_probs, [s.crevasse_mask for s in val_scenes])
    print(f"Validation threshold {threshold:.3f}  val Dice {val_dice:.4f}")

    test_probs = [model.predict_image(f) for f in test_feats]
    test_masks = [s.crevasse_mask for s in test_scenes]
    raw_preds = [p >= threshold for p in test_probs]
    clean_preds = [postprocess.clean_prediction(p, min_size=12) for p in raw_preds]
    otsu_preds = [baseline.otsu_segment(s.intensity, looks=LOOKS) for s in test_scenes]

    all_scores = np.concatenate([p.reshape(-1) for p in test_probs])
    all_labels = np.concatenate([m.reshape(-1) for m in test_masks])
    # Otsu "score" for AUC: negative filtered log-intensity (darker = likelier).
    from src import filters
    otsu_scores = np.concatenate([
        (-np.log(np.maximum(filters.lee_filter(s.intensity, 5, LOOKS), 1e-6))).reshape(-1)
        for s in test_scenes])

    per_scene = []
    for s, prob, clean, otsu in zip(test_scenes, test_probs, clean_preds, otsu_preds):
        m = metrics.dice_iou_precision_recall(clean, s.crevasse_mask)
        o = metrics.dice_iou_precision_recall(otsu, s.crevasse_mask)
        true_len = postprocess.estimate_length_px(s.crevasse_mask)
        pred_len = postprocess.estimate_length_px(clean)
        per_scene.append({
            "seed": s.seed, "n_crevasses": s.n_crevasses,
            "true_fraction": round(s.crevasse_fraction, 5),
            "pred_fraction": round(float(clean.mean()), 5),
            "dice": round(m["dice"], 4), "iou": round(m["iou"], 4),
            "otsu_dice": round(o["dice"], 4),
            "true_length_px": true_len, "pred_length_px": pred_len,
            "length_rel_error": round(abs(pred_len - true_len) / max(true_len, 1), 4),
            "density_abs_error": round(abs(float(clean.mean()) - s.crevasse_fraction), 5),
        })

    # --- speckle robustness: same test geometry, varying number of looks ---
    speckle = {}
    for looks in (1.0, 2.0, 4.0, 8.0, 16.0):
        scenes = [generate_scene(s, size=SIZE, looks=looks) for s in TEST_SEEDS[:8]]
        preds = []
        for s in scenes:
            f = feat.extract_features(s.intensity, looks)
            prob = model.predict_image(f)
            preds.append(postprocess.clean_prediction(prob >= threshold, 12))
        speckle[str(looks)] = pooled(preds, [s.crevasse_mask for s in scenes])
        print(f"  looks={looks}: Dice {speckle[str(looks)]['dice']:.4f}")

    results = {
        "seed": SEED, "image_size": SIZE, "looks": LOOKS,
        "n_train_scenes": len(train_scenes), "n_val_scenes": len(val_scenes),
        "n_test_scenes": len(test_scenes),
        "n_training_pixels": int(len(x_train)),
        "feature_names": feat.FEATURE_NAMES,
        "threshold_from_validation": round(threshold, 4),
        "validation_dice": round(val_dice, 4),
        "final_train_loss": round(model.history[-1]["loss"], 4),
        "test_mlp_raw": {k: round(v, 4) for k, v in pooled(raw_preds, test_masks).items()},
        "test_mlp_postprocessed": {k: round(v, 4) for k, v in pooled(clean_preds, test_masks).items()},
        "test_otsu_baseline": {k: round(v, 4) for k, v in pooled(otsu_preds, test_masks).items()},
        "test_roc_auc_mlp": round(metrics.roc_auc(all_scores, all_labels), 4),
        "test_pr_auc_mlp": round(metrics.average_precision(all_scores, all_labels), 4),
        "test_roc_auc_darkness": round(metrics.roc_auc(otsu_scores, all_labels), 4),
        "test_pr_auc_darkness": round(metrics.average_precision(otsu_scores, all_labels), 4),
        "mean_per_scene_dice": round(float(np.mean([p["dice"] for p in per_scene])), 4),
        "mean_length_rel_error": round(float(np.mean([p["length_rel_error"] for p in per_scene])), 4),
        "mean_density_abs_error": round(float(np.mean([p["density_abs_error"] for p in per_scene])), 5),
        "speckle_sweep_dice": {k: round(v["dice"], 4) for k, v in speckle.items()},
        "per_scene": per_scene,
        "runtime_seconds": round(time.time() - t0, 1),
        "data_note": "Fully synthetic seeded SAR-like scenes; no real SAR data.",
    }

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "docs" / "images").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "results" / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)

    # ------------------------------------------------------------- figures
    # 1) Example panels: intensity / ground truth / probability / prediction
    fig, axes = plt.subplots(3, 4, figsize=(13, 9))
    for row, idx in enumerate((0, 5, 11)):
        s = test_scenes[idx]
        axes[row, 0].imshow(np.log(np.maximum(s.intensity, 1e-6)), cmap="gray")
        axes[row, 0].set_title(f"Scene {s.seed}: log SAR intensity")
        axes[row, 1].imshow(s.crevasse_mask, cmap="gray_r")
        axes[row, 1].set_title("Ground-truth crevasses")
        axes[row, 2].imshow(test_probs[idx], cmap="viridis", vmin=0, vmax=1)
        axes[row, 2].set_title("MLP probability")
        overlay = np.dstack([np.log(np.maximum(s.intensity, 1e-6))] * 3)
        overlay = (overlay - overlay.min()) / max(overlay.ptp(), 1e-9)
        overlay[clean_preds[idx]] = [1.0, 0.15, 0.15]
        axes[row, 3].imshow(overlay)
        axes[row, 3].set_title(f"Prediction overlay (Dice {per_scene[idx]['dice']:.3f})")
        for ax in axes[row]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Synthetic glacier SAR crevasse segmentation (held-out scenes)",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "images" / "example_segmentations.png", dpi=130)
    plt.close(fig)

    # 2) ROC + PR curves, MLP vs darkness score
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for scores, label in ((all_scores, "MLP pipeline"), (otsu_scores, "Darkness (Otsu score)")):
        fpr, tpr = metrics.roc_curve(scores, all_labels)
        axes[0].plot(fpr, tpr, label=label)
        rec, prec = metrics.pr_curve(scores, all_labels)
        axes[1].plot(rec, prec, label=label)
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].set_title(f"ROC (MLP AUC {results['test_roc_auc_mlp']:.4f} vs "
                      f"darkness {results['test_roc_auc_darkness']:.4f})")
    axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title(f"Precision-recall (MLP AP {results['test_pr_auc_mlp']:.4f} vs "
                      f"darkness {results['test_pr_auc_darkness']:.4f})")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "images" / "roc_pr_curves.png", dpi=130)
    plt.close(fig)

    # 3) Per-scene Dice + speckle robustness
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    x = np.arange(len(per_scene))
    axes[0].bar(x - 0.2, [p["dice"] for p in per_scene], width=0.4, label="MLP + postprocess")
    axes[0].bar(x + 0.2, [p["otsu_dice"] for p in per_scene], width=0.4, label="Otsu baseline")
    axes[0].set_xlabel("Held-out test scene"); axes[0].set_ylabel("Dice")
    axes[0].set_title("Per-scene Dice"); axes[0].legend(); axes[0].grid(alpha=0.3, axis="y")
    looks_vals = [float(k) for k in speckle]
    axes[1].plot(looks_vals, [speckle[k]["dice"] for k in speckle], "o-")
    axes[1].set_xscale("log", base=2)
    axes[1].set_xticks(looks_vals); axes[1].set_xticklabels([str(int(v)) for v in looks_vals])
    axes[1].set_xlabel("SAR looks (higher = less speckle)"); axes[1].set_ylabel("Dice")
    axes[1].set_title("Dice vs speckle level (same geometry)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "images" / "per_scene_and_speckle.png", dpi=130)
    plt.close(fig)

    # 4) Feature example: ridge response + coherence on one scene
    s = test_scenes[0]
    f = test_feats[0]
    names = feat.FEATURE_NAMES
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    panels = [("log_lee", "Lee-filtered log intensity"),
              ("ridge_max_s1", "Max oriented ridge response"),
              ("coherence", "Structure-tensor coherence"),
              ("blackhat5", "Black-hat response")]
    for ax, (name, title) in zip(axes, panels):
        ax.imshow(f[:, :, names.index(name)], cmap="viridis")
        ax.set_title(title, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"Feature maps, scene {s.seed}", fontsize=12)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "images" / "feature_maps.png", dpi=130)
    plt.close(fig)

    print(json.dumps({k: v for k, v in results.items() if k != "per_scene"}, indent=2))


if __name__ == "__main__":
    main()
