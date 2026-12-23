#!/usr/bin/env python
"""Figures for the revision (input/output change, strength sweep, controls).

Reads the JSON produced by scripts 27-29 and the external-benchmark summaries,
writes PNG/PDF figures to reports/diffusion_reproduction/revision/figures/.
Run with a figure name, or no argument for all available figures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REV = ROOT / "reports/diffusion_reproduction/revision"
FIG = ROOT / "outputs/figures"
RUN = ROOT / "outputs/earsynth_diffusion_img2img_realid_stage7strong"

# Reference categorical order (blue, orange, aqua) + neutral reference gray.
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
GRAY, INK, MUTED, GRID = "#8a8984", "#0b0b0b", "#52514e", "#e6e5e1"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "legend.fontsize": 7.5,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("wrote", FIG / f"{name}.png")


def _img(path: Path, size: int = 224) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS))


def fig_change_distributions() -> None:
    rows = [r for r in json.load(open(REV / "input_output_change_rows.json")) if r["accepted"]]
    dist = np.load(REV / "input_output_change_distributions.npz")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))

    ax = axes[0]
    bins = np.linspace(0, 1, 51)
    ax.hist(dist["real_pair_ssim"], bins=bins, color=GRAY, alpha=0.55, label="two real images, same identity")
    ax.hist([r["ssim"] for r in rows], bins=bins, color=BLUE, alpha=0.85, label="generated vs. its own input")
    ax.hist([r["roundtrip_ssim"] for r in rows], bins=bins, color=ORANGE, alpha=0.85, label="input resized 224→160→224 (no diffusion)")
    ax.set_xlabel("SSIM (higher = more similar)")
    ax.set_ylabel("Images / pairs")
    ax.set_title("(a) Pixel-space similarity", loc="left")
    ax.set_yscale("log")
    ax.legend(loc="upper left")

    ax = axes[1]
    bins = np.linspace(-0.4, 1.0, 57)
    w_imp = np.ones(len(dist["impostor"])) / len(dist["impostor"])
    w_gen = np.ones(len(dist["genuine"])) / len(dist["genuine"])
    syn = np.array([r["cos_to_input"] for r in rows])
    ax.hist(dist["impostor"], bins=bins, weights=w_imp, color=GRAY, alpha=0.45, label="real, different identities")
    ax.hist(dist["genuine"], bins=bins, weights=w_gen, color=AQUA, alpha=0.7, label="real, same identity")
    ax.hist(syn, bins=bins, weights=np.ones(len(syn)) / len(syn), color=BLUE, alpha=0.85, label="generated vs. its own input")
    ax.set_xlabel("Encoder cosine similarity")
    ax.set_ylabel("Fraction")
    ax.set_title("(b) Recognition-space similarity", loc="left")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, "input_output_change_distributions")


def fig_input_output_pairs(n: int = 6) -> None:
    """Input | generated | |difference| x4 for accepted images spanning the SSIM range."""
    rows = sorted([r for r in json.load(open(REV / "input_output_change_rows.json")) if r["accepted"]], key=lambda r: r["ssim"])
    picks = [rows[int(round(q * (len(rows) - 1)))] for q in np.linspace(0.02, 0.98, n)]
    fig, axes = plt.subplots(3, n, figsize=(7.0, 3.75))
    for j, r in enumerate(picks):
        a = _img(RUN / r["init_image"])
        b = _img(RUN / r["generated"])
        d = np.clip(np.abs(a.astype(float) - b.astype(float)) * 4, 0, 255).astype(np.uint8)
        for i, im in enumerate([a, b, d]):
            ax = axes[i, j]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
        axes[1, j].set_xlabel(f"SSIM {r['ssim']:.2f} · cos {r['cos_to_input']:.2f}", fontsize=7, color=MUTED)
    for i, lab in enumerate(["Real input", "Generated\n(ρ = 0.08)", "|Difference| ×4"]):
        axes[i, 0].set_ylabel(lab, fontsize=8, color=INK)
    fig.tight_layout(h_pad=0.4, w_pad=0.2)
    save(fig, "input_output_pairs_rho008")


SWEEP = REV / "strength_sweep"


def fig_strength_grid(sources=(0, 5, 11, 19, 30), seed: int = 11) -> None:
    """Rows = real inputs, columns = input then increasing img2img strength."""
    summary = json.load(open(SWEEP / "strength_sweep_summary.json"))
    strengths = [float(s) for s in summary["per_strength"]]
    cols = len(strengths) + 1
    fig, axes = plt.subplots(len(sources), cols, figsize=(7.0, 0.92 * len(sources) + 0.35))
    for i, si in enumerate(sources):
        ims = [_img(SWEEP / "images" / f"src{si:02d}_input.png")]
        ims += [_img(SWEEP / "images" / f"src{si:02d}_s{int(round(s * 100)):03d}_seed{seed}.jpg") for s in strengths]
        for j, im in enumerate(ims):
            ax = axes[i, j]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(j == 0)
                sp.set_color(INK)
                sp.set_linewidth(1.2)
    axes[0, 0].set_title("Real input", fontsize=7.5)
    for j, s in enumerate(strengths, start=1):
        axes[0, j].set_title(f"ρ = {s:g}", fontsize=7.5, fontweight="bold" if abs(s - 0.08) < 1e-6 else "normal")
    fig.tight_layout(h_pad=0.15, w_pad=0.15)
    save(fig, "strength_sweep_grid")


def fig_strength_tradeoff() -> None:
    summary = json.load(open(SWEEP / "strength_sweep_summary.json"))
    rows = json.load(open(SWEEP / "strength_sweep_rows.json"))
    strengths = [float(s) for s in summary["per_strength"]]
    ps = summary["per_strength"]
    ref = summary["real_input_reference"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharex=True)

    ax = axes[0]
    ssim = [ps[f"{s:.2f}"]["ssim_to_input"] for s in strengths]
    nn = [ps[f"{s:.2f}"]["nn_real_is_input"] for s in strengths]
    ax.plot(strengths, ssim, "-o", color=BLUE, lw=2, ms=4.5, label="SSIM to own input")
    ax.plot(strengths, nn, "-s", color=ORANGE, lw=2, ms=4.5, label="nearest real image = own input")
    real_ssim = float(np.mean(np.load(REV / "input_output_change_distributions.npz")["real_pair_ssim"]))
    ax.axhline(real_ssim, color=GRAY, lw=1.2, ls="--")
    ax.text(0.40, real_ssim - 0.03, "SSIM, two real images of one identity", ha="left", va="top", fontsize=7, color=MUTED)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("img2img strength ρ")
    ax.set_ylabel("Score / rate")
    ax.set_title("(a) How close is the output to its input?", loc="left")
    ax.legend(loc="upper right")

    ax = axes[1]
    r1 = [ps[f"{s:.2f}"]["rank1_identity_correct"] for s in strengths]
    # Per-source bootstrap 95% interval for identity rank-1.
    rng = np.random.default_rng(0)
    lo, hi = [], []
    for s in strengths:
        by_src = {}
        for r in rows:
            if abs(r["strength"] - s) < 1e-9:
                by_src.setdefault(r["source"], []).append(r["rank1_identity_correct"])
        vals = np.array([np.mean(v) for v in by_src.values()])
        boots = [rng.choice(vals, len(vals)).mean() for _ in range(2000)]
        lo.append(np.percentile(boots, 2.5))
        hi.append(np.percentile(boots, 97.5))
    ax.fill_between(strengths, lo, hi, color=AQUA, alpha=0.18, lw=0)
    ax.plot(strengths, r1, "-o", color=AQUA, lw=2, ms=4.5)
    ax.axhline(ref["rank1_identity_correct"], color=GRAY, lw=1.2, ls="--")
    ax.text(1.0, ref["rank1_identity_correct"] - 0.03, "real input (upper reference)", ha="right", va="top", fontsize=7, color=MUTED)
    ax.axhline(1 / 131, color=GRAY, lw=0.8, ls=":")
    ax.text(1.0, 1 / 131 + 0.015, "chance (1/131)", ha="right", va="bottom", fontsize=7, color=MUTED)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("img2img strength ρ")
    ax.set_ylabel("Closed-set identity Rank-1")
    ax.set_title("(b) Is the source identity kept? (95% CI)", loc="left")
    for a in axes:
        a.axvline(0.08, color=INK, lw=0.6, alpha=0.4)
    fig.tight_layout()
    save(fig, "strength_sweep_tradeoff")


GEN_RUN = ROOT / "outputs/earsynth_diffusion_img2img_realid_earvn"


def _accepted_rows() -> list[dict]:
    return json.load(open(REV / "accepted_vs_input_rows.json"))


def _tile(ax, im, frame=False) -> None:
    ax.imshow(im)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(frame)


def fig1_strip(n: int = 6) -> None:
    """Figure 1 bottom strip: real inputs (top) and accepted outputs (bottom)."""
    rows = sorted(_accepted_rows(), key=lambda r: r["ssim"])
    seen, picks = set(), []
    for q in np.linspace(0.1, 0.9, 40):
        r = rows[int(round(q * (len(rows) - 1)))]
        if r["identity"] not in seen:
            seen.add(r["identity"])
            picks.append(r)
        if len(picks) == n:
            break
    fig, axes = plt.subplots(2, n, figsize=(4.6, 1.75))
    for j, r in enumerate(picks):
        _tile(axes[0, j], _img(GEN_RUN / r["init_image"]))
        _tile(axes[1, j], _img(GEN_RUN / r["generated"]))
    axes[0, 0].set_ylabel("Real input", fontsize=7)
    axes[1, 0].set_ylabel("Generated", fontsize=7)
    fig.tight_layout(h_pad=0.15, w_pad=0.15)
    save(fig, "fig1_source_generated_strip")


def fig_source_generated_pairs(n: int = 7, seed: int = 3) -> None:
    """Input / accepted output / |difference| x5, ordered by increasing SSIM.

    First, middle and last columns are the lowest-, median- and highest-SSIM
    pairs; the remaining columns are drawn at random.
    """
    rows = sorted(_accepted_rows(), key=lambda r: r["ssim"])
    fixed = [0, len(rows) // 2, len(rows) - 1]
    rng = np.random.default_rng(seed)
    pool = [i for i in range(len(rows)) if i not in fixed]
    idx = sorted(fixed + list(rng.choice(pool, n - 3, replace=False)))
    fig, axes = plt.subplots(3, n, figsize=(7.0, 3.35))
    for j, k in enumerate(idx):
        r = rows[k]
        a = _img(GEN_RUN / r["init_image"])
        b = _img(GEN_RUN / r["generated"])
        d = np.clip(np.abs(a.astype(float) - b.astype(float)) * 5, 0, 255).astype(np.uint8)
        for i, im in enumerate([a, b, d]):
            _tile(axes[i, j], im)
        axes[2, j].set_xlabel(f"SSIM {r['ssim']:.2f}\ncos {r['cos_input']:.2f}", fontsize=6.5, color=MUTED)
    for i, lab in enumerate(["Real input", "Generated\n(ρ = 0.08)", "|Difference| ×5"]):
        axes[i, 0].set_ylabel(lab, fontsize=7.5, color=INK)
    fig.tight_layout(h_pad=0.3, w_pad=0.2)
    save(fig, "source_generated_pairs")


def fig_identity_consistency() -> None:
    d = np.load(REV / "accepted_vs_input_distributions.npz")
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    bins = np.linspace(-0.3, 1.0, 66)

    def w(x):
        return np.ones(len(x)) / len(x)

    def lab(key, text):
        return f"{text} (mean {float(d[key].mean()):.2f})"

    ax.hist(d["iii"], bins=bins, weights=w(d["iii"]), color=GRAY, alpha=0.45,
            label=lab("iii", "(iii) real input vs. other real images, same identity"))
    ax.hist(d["ii"], bins=bins, weights=w(d["ii"]), histtype="step", color=ORANGE, lw=1.8,
            label=lab("ii", "(ii) accepted vs. other real images, same identity"))
    ax.hist(d["iv"], bins=bins, weights=w(d["iv"]), color=AQUA, alpha=0.75,
            label=lab("iv", "(iv) accepted vs. closest image of another identity"))
    ax.hist(d["i"], bins=bins, weights=w(d["i"]), color=BLUE, alpha=0.85,
            label=lab("i", "(i) accepted vs. its own real input"))
    ax.set_xlabel("Encoder cosine similarity (higher = more similar)")
    ax.set_ylabel("Fraction")
    handles, labels = ax.get_legend_handles_labels()
    order = [3, 1, 0, 2]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center",
              bbox_to_anchor=(0.5, -0.24), ncol=1, fontsize=7)
    fig.tight_layout()
    save(fig, "identity_consistency_recomputed")

def fig_few_real_ablation() -> None:
    """Mean metrics vs. k with the base encoder and the controls as references."""
    res = {r["key"]: r for r in json.load(open(REV / "control_results.json"))}
    ks = [0, 1, 2, 4, 8]
    panels = [("mean_eer", "Mean EER (%) ↓"), ("mean_template_eer", "Mean template EER (%) ↓"),
              ("mean_rank1", "Mean Rank-1 (%) ↑")]
    extra = [  # key, label, colour, marker, horizontal dodge so coincident points stay visible
        ("copy_b0", "real inputs instead of generated", ORANGE, "s", 0.35),
        ("copy_b8", None, ORANGE, "s", 0.35),
        ("real_b8", "no generated images", AQUA, "^", 0.7),
        ("syn015_b0", "generated, ρ = 0.15", VIOLET, "D", -0.35),
        ("syn015_b8", None, VIOLET, "D", -0.35),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45))
    for ax, (m, title) in zip(axes, panels):
        xs = [k for k in ks if f"syn008_b{k}" in res]
        ax.plot(xs, [res[f"syn008_b{k}"][m] for k in xs], "-o", color=BLUE, lw=2, ms=5, mec="white", mew=1,
                label="generated, ρ = 0.08", zorder=3)
        ax.axhline(res["base"][m], color=GRAY, lw=1.2, ls="--", label="base encoder, no adaptation", zorder=1)
        for key, lab, col, mk, dx in extra:
            if key in res:
                ax.plot(res[key]["real_per_id"] + dx, res[key][m], mk, color=col, ms=6.5, mec="white", mew=1,
                        label=lab, zorder=4)
        ax.set_xticks(ks)
        ax.set_xlim(-0.7, 9.0)
        ax.set_xlabel("k, real crops per identity added")
        ax.set_title(title, loc="left")
        lo = min([res[k][m] for k in res])
        hi = max([res[k][m] for k in res])
        pad = max(0.15, (hi - lo) * 0.3)
        ax.set_ylim(lo - pad, hi + pad)
    handles, labels = [], []
    for h, l in zip(*axes[0].get_legend_handles_labels()):
        if l and not l.startswith("_") and l not in labels:
            handles.append(h)
            labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), fontsize=7.5)
    fig.tight_layout()
    save(fig, "few_real_ablation_revised")


V2 = ROOT / "outputs/eargen_v2"


def fig_eargen_samples(n_ids: int = 7) -> None:
    """Held-out real images vs. EarGen v2 samples (from noise) for evenly spaced identities.

    Identities are taken at fixed intervals (not selected); each sample is marked
    with whether the clean encoder assigns it to the right identity (closed-set,
    held-out prototypes).
    """
    ev = V2 / "eval/step040000_g3"
    rows = json.load(open(ev / "rows.json"))
    index = json.load(open(V2 / "data/index.json"))
    ids = sorted({r["identity"] for r in rows})
    sel = ids[:: len(ids) // n_ids][:n_ids]
    n_real, n_gen = 3, 4
    fig, axes = plt.subplots(n_ids, n_real + n_gen, figsize=(7.0, 1.02 * n_ids + 0.3),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.06})
    for y, iid in enumerate(sel):
        real = [V2 / "data" / r["path"] for r in index["records"] if r["identity"] == iid and r["split"] == "holdout"][:n_real]
        gen = [r for r in rows if r["identity"] == iid][:n_gen]
        for x in range(n_real + n_gen):
            ax = axes[y, x]
            if x < n_real:
                _tile(ax, _img(real[x]))
            else:
                g = gen[x - n_real]
                _tile(ax, _img(ev / g["path"]))
                ax.text(0.04, 0.04, "✓" if g["rank1_correct"] else "✗", transform=ax.transAxes, fontsize=8,
                        color="white", fontweight="bold", va="bottom",
                        bbox=dict(boxstyle="round,pad=0.12", fc=AQUA if g["rank1_correct"] else ORANGE, ec="none"))
    axes[0, 1].set_title("Held-out real images (never seen)", fontsize=8)
    axes[0, n_real + 1].set_title("Generated from noise (EarGen)", fontsize=8, x=1.0)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.01)
    save(fig, "eargen_samples")


def fig_eargen_novelty() -> None:
    """SSIM to the closest training image of the same identity."""
    rows = json.load(open(V2 / "eval/step040000_g3/rows.json"))
    acc = json.load(open(REV / "accepted_vs_input_rows.json"))
    gen = [r["nn_train_ssim_same_id"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.0, 2.3))
    bins = np.linspace(0.1, 1.0, 46)
    ax.hist([r["ssim"] for r in acc], bins=bins, weights=np.ones(len(acc)) / len(acc), color=ORANGE, alpha=0.85,
            label="image-to-image, ρ = 0.08: SSIM to its own input")
    ax.hist(gen, bins=bins, weights=np.ones(len(gen)) / len(gen), color=BLUE, alpha=0.85,
            label="EarGen (from noise): SSIM to closest training image")
    ax.axvline(0.8, color=INK, lw=0.8, ls=":")
    ax.text(0.79, ax.get_ylim()[1] * 0.92, "copy\nthreshold", fontsize=7, color=MUTED, va="top", ha="right")
    ax.set_xlabel("SSIM (higher = closer to an existing real image)")
    ax.set_ylabel("Fraction")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.3), fontsize=7)
    fig.tight_layout()
    save(fig, "eargen_novelty")


def fig_eargen_training() -> None:
    """EER of verifiers trained on real vs. generated vs. both (clean EarVN split)."""
    res = {r["key"]: r for r in json.load(open(ROOT / "outputs/eargen_v1/verifier_results.json"))}
    ds = [("EarVN1", "EarVN1.0\n(clean)"), ("AMI", "AMI"), ("IITDelhi", "IITDelhi"), ("UERC", "UERC"), ("mean", "Mean")]
    groups = [("real_131xall", "Real only (16,073)", GRAY),
              ("gen2_131x120", "Generated only (14,923)", BLUE),
              ("real_plus_gen2", "Real + generated", AQUA)]
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    w = 0.26
    for k, (key, lab, col) in enumerate(groups):
        r = res[key]
        vals = [r[f"{d}_eer"] if d != "mean" else r["mean_eer"] for d, _ in ds]
        xs = np.arange(len(ds)) + (k - 1) * w
        ax.bar(xs, vals, w * 0.92, color=col, label=lab)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.3, color=MUTED)
    ax.set_xticks(np.arange(len(ds)))
    ax.set_xticklabels([l for _, l in ds])
    ax.set_ylabel("EER (%) ↓")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    save(fig, "eargen_training")


def fig_eargen_pipeline() -> None:
    """Figure 1: compact EarGen pipeline (labels + images only; details in the caption)."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    index = json.load(open(V2 / "data/index.json"))
    rows = json.load(open(V2 / "eval/step040000_g3/rows.json"))
    iid = sorted({r["identity"] for r in rows})[45]
    real = [V2 / "data" / r["path"] for r in index["records"] if r["identity"] == iid and r["split"] == "train"][:3]
    gen = [V2 / "eval/step040000_g3" / r["path"] for r in rows if r["identity"] == iid][:3]
    rng = np.random.default_rng(0)

    W = 7.0                               # inches (text width)
    gap, pad, arrow_w = 0.05, 0.07, 0.24  # inches
    y0, title_h = 0.03, 0.17
    wb = 0.85                             # encoder box width
    # 8 thumbnails across (3 + 2 + 3) plus fixed widths must fill W exactly.
    fixed = 0.02 + 3 * arrow_w + wb + (2 * gap + 2 * pad) * 2 + (0.26 + 2 * pad)
    t = (W - 0.02 - fixed) / 8
    H = t + title_h + 2 * y0 + 0.07
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def box(x, w, title, color):
        h = H - 2 * y0
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=color, ec="none", alpha=0.16))
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="none", ec=MUTED, lw=0.6))
        ax.text(x + w / 2, H - y0 - 0.03, title, ha="center", va="top", fontsize=7, fontweight="bold", color=INK)

    def image(x, arr):
        y = y0 + (H - 2 * y0 - title_h - t) / 2
        iax = fig.add_axes([x / W, y / H, t / W, t / H])
        iax.imshow(arr)
        iax.axis("off")

    def arrow(x0, x1):
        yc = y0 + (H - 2 * y0 - title_h) / 2
        ax.add_patch(FancyArrowPatch((x0, yc), (x1, yc), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=MUTED))

    x = 0.02
    # (a) real identity: three real images
    wa = 3 * t + 2 * gap + 2 * pad
    box(x, wa, "(a) Real identity", GRAY)
    for k, p in enumerate(real):
        image(x + pad + k * (t + gap), _img(p, 128))
    x += wa
    arrow(x + 0.03, x + arrow_w - 0.03); x += arrow_w
    # (b) encoder -> identity vector
    box(x, wb, "(b) Encoder", AQUA)
    yc = y0 + (H - 2 * y0 - title_h) / 2
    vax = fig.add_axes([(x + 0.1) / W, (yc - 0.09) / H, (wb - 0.2) / W, 0.18 / H])
    vax.imshow(rng.normal(0, 1, (1, 20)), cmap="Blues", aspect="auto")
    vax.set_xticks([]); vax.set_yticks([])
    for sp in vax.spines.values():
        sp.set_color(MUTED); sp.set_linewidth(0.5)
    ax.text(x + wb / 2, yc - 0.14, r"$\mathbf{c}$", ha="center", va="top", fontsize=7, color=MUTED)
    x += wb
    arrow(x + 0.03, x + arrow_w - 0.03); x += arrow_w
    # (c) EarGen: noise -> sample
    wc = 2 * t + 0.26 + 2 * pad
    box(x, wc, "(c) EarGen", BLUE)
    noise = (0.5 + 0.18 * rng.normal(0, 1, (32, 32, 1))).clip(0, 1).repeat(3, axis=2)
    image(x + pad, noise)
    ax.add_patch(FancyArrowPatch((x + pad + t + 0.03, yc), (x + pad + t + 0.23, yc), arrowstyle="-|>",
                                 mutation_scale=7, lw=0.8, color=MUTED))
    image(x + pad + t + 0.26, _img(gen[0], 128))
    x += wc
    arrow(x + 0.03, x + arrow_w - 0.03); x += arrow_w
    # (d) filtered synthetic set
    wd = 3 * t + 2 * gap + 2 * pad
    box(x, wd, "(d) Filtered synthetic set", ORANGE)
    for k, p in enumerate(gen):
        image(x + pad + k * (t + gap), _img(p, 128))
    fig.savefig(FIG / "eargen_pipeline.png", dpi=300)
    fig.savefig(FIG / "eargen_pipeline.pdf")
    plt.close(fig)
    print("wrote", FIG / "eargen_pipeline.png", "used width", round(x + wd, 2), "of", W)

FIGURES = {
    "change": fig_change_distributions,
    "pairs": fig_input_output_pairs,
    "sweep_grid": fig_strength_grid,
    "sweep_curve": fig_strength_tradeoff,
    "fig1_strip": fig1_strip,
    "pairs_paper": fig_source_generated_pairs,
    "identity": fig_identity_consistency,
    "few_real": fig_few_real_ablation,
    "eargen_samples": fig_eargen_samples,
    "eargen_novelty": fig_eargen_novelty,
    "eargen_training": fig_eargen_training,
    "eargen_pipeline": fig_eargen_pipeline,
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGURES)
    for name in names:
        FIGURES[name]()
