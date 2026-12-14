# Sparse-View 3D Gaussian Splatting with Monocular Depth Priors

**When you only have 3–6 photos of a scene, 3D Gaussian Splatting falls apart. We fix its starting point.** Instead of the near-empty Structure-from-Motion point cloud, we initialize 3DGS with a dense cloud lifted from **MiDaS monocular depth**, scale-aligned to COLMAP by least squares. Nothing in the 3DGS training loop changes.

<p align="center"><img src="assets/vanilla_vs_ours.gif" width="640" alt="Vanilla 3DGS vs depth-lifted initialization at 6 views"></p>

<p align="center">
<b>+2.03 dB PSNR</b> &nbsp;·&nbsp; <b>2.1× SSIM</b> at 6 views &nbsp;·&nbsp; generalizes to a second scene (+1.17 dB) &nbsp;·&nbsp; only <b>~3 min</b> extra preprocessing
</p>

> Team project for **EEE 515 Machine Vision & Pattern Recognition**, Arizona State University (Spring 2026).
> **Aadya Bubber · Divyaraj Nakum · Gerald Bowers · Suyash Dhir.** Original team repository: [suyash-asu/sparse-lang-3dgs](https://github.com/suyash-asu/sparse-lang-3dgs). Slides: [docs/EEE515_Final_Presentation.pdf](docs/EEE515_Final_Presentation.pdf)

---

## The problem

3D Gaussian Splatting (3DGS) represents a scene as millions of small 3D Gaussians and renders new viewpoints in real time. It is usually trained from **100–300 photos**. Robots, AR headsets and quick field captures often have only a handful.

With few photos, COLMAP's Structure-from-Motion has very little overlap to triangulate from, so the Gaussians start with almost no geometry. They then stretch into **needle-like artifacts** that overfit the training views and fail on new ones.

<p align="center"><img src="assets/sparse_view_failure.png" width="720" alt="Dense vs sparse 3DGS"></p>

## Method: depth-lifted initialization

```
 3–6 RGB images
      │
 ① MiDaS DPT-Large ──────────► relative (inverse) depth per image, known only up to scale & shift
      │
 ② Least-squares alignment ──► fit  s·d_mono + b ≈ d_COLMAP  on 3k–6k SfM anchor points per image
      │                         (scale factors range 7.97× – 40.02× across views)
 ③ Back-projection (stride 4) ► X_world = Rᵀ( d·K⁻¹[u v 1]ᵀ − t )  → ~33k coloured points per image
      │
 ④ Vanilla 3DGS ─────────────► use the dense PLY as sparse/0/points3D.ply, train 30k iterations, no code changes
```

**Scale alignment is the key step.** Without it (scale fixed to 1), results drop *below* the baseline (8.16 dB vs 9.54 dB at 6 views). With per-image alignment they rise to 11.57 dB.

## Results

### Truck scene (Tanks & Temples, 251 images in total)

| Method | Views | Init. points | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|---|
| 3DGS dense (reference) | 251 | 136,029 | 25.42 | 0.885 | 0.142 |
| 3DGS vanilla | 3 | 136,029 | 9.85 | 0.178 | 0.647 |
| **Ours** | **3** | 100,657 | 9.73 | 0.178 | 0.647 |
| 3DGS vanilla | 6 | 136,029 | 9.54 | 0.147 | 0.678 |
| **Ours** | **6** | 199,225 | **11.57 (+2.03)** | **0.313 (2.1×)** | **0.543** |
| 3DGS vanilla | 12 | 136,029 | 15.56 | 0.553 | 0.392 |
| Ours | 12 | 402,734 | 12.65 ↓ | 0.321 ↓ | 0.575 ↑ |

<p align="center"><img src="assets/truck_6view_comparison.png" width="900" alt="6-view comparison"></p>

### Train scene (generalization check)

| Method | Views | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|
| 3DGS vanilla | 6 | 10.31 | 0.374 | 0.458 |
| **Ours** | **6** | **11.49 (+1.17)** | **0.427** | **0.456** |
| 3DGS vanilla | 12 | 11.75 | 0.446 | 0.470 |

Our 6-view result nearly matches vanilla 3DGS with **twice as many** views.

### When to use it: the operating envelope

| Views | COLMAP geometry | Effect of depth prior |
|---|---|---|
| 3 | very poor, but the depth cloud is also small | neutral |
| **6** | **nearly degenerate** | **strongest gain (+2.03 dB)** |
| 12 | already reliable | **hurts (−2.91 dB)**: an over-dense init crowds 3DGS's adaptive densification |

<p align="center"><img src="assets/truck_12view_comparison.png" width="900" alt="12-view comparison"></p>

**Guideline:** use depth-lifted initialization when SfM is expected to fail (about 6 images or fewer). With 12 or more, use vanilla 3DGS.

---

## Hypothesis 2: does better geometry give better language grounding? (my part)

I set up and ran **[LangSplat](https://github.com/minghanqin/LangSplat)** on top of both 6-view models. LangSplat attaches CLIP language features to every Gaussian (via SAM masks and a per-scene autoencoder), so you can type a query like *"wheel"* and get a 3D relevancy map. Five queries were tested: `truck`, `wheel`, `wood`, `road`, `tree`.

**Metric:** the Shannon entropy of each relevancy map (lower = sharper localization), implemented in [`scripts/relevancy_entropy.py`](scripts/relevancy_entropy.py).

| Query | Vanilla (nats) | Ours (nats) | Δ |
|---|---|---|---|
| truck | 13.146 | 13.183 | +0.037 |
| wheel | 13.168 | 13.177 | +0.009 |
| wood | 13.146 | 13.143 | −0.003 |
| road | 13.178 | 13.181 | +0.003 |
| tree | 13.158 | 13.109 | −0.049 |

<p align="center"><img src="assets/langsplat_wheel_relevancy.png" width="800" alt="LangSplat relevancy maps for 'wheel'"></p>

**Result: a null finding, and an informative one.** For these renders the largest possible entropy (a perfectly flat map) is ln(979 × 546) ≈ **13.19 nats**, and every value above is within 0.1 of that ceiling. Both models' relevancy maps are close to uniform. At 6 views the language field is badly underconstrained, whatever the initial geometry. The +2 dB geometric gain does **not** carry over into better semantic grounding at this sparsity.

---

## Repository layout

```
our_method/
  subsample_views.py   # pick N evenly spaced views; filter COLMAP images.bin to match
  depth_init.py        # MiDaS depth → least-squares scale/shift alignment → back-projection → PLY
scripts/
  run_sparse_experiment.sh  # subsample → depth init → train/render/metrics with official 3DGS (both variants)
  relevancy_entropy.py      # Hypothesis-2 metric (+ a --demo that runs on CPU)
tests/
  test_geometry.py     # CPU-only checks: rotation, back-projection round-trip, scale recovery
docs/
  EEE515_Final_Presentation.pdf
assets/                # figures used above
```

## Running it

**Quick check on a laptop (no GPU, no dataset):**
```bash
pip install numpy plyfile opencv-python pytest
python -m pytest tests -q                    # geometry is correct
python scripts/relevancy_entropy.py --demo   # see what the entropy numbers mean
```

**Full experiment (GPU; we used one A100 80 GB on ASU's Sol cluster, ~33 min per run):**
```bash
# workspace/{gaussian-splatting, sparse-view-3dgs-depth-priors, data/tandt/truck}
git clone https://github.com/graphdeco-inria/gaussian-splatting --recursive   # follow its install guide
pip install -r requirements.txt
bash scripts/run_sparse_experiment.sh ../data/tandt/truck 6
```
Data: the Tanks & Temples *truck* and *train* scenes in COLMAP format (the version distributed with the 3DGS repo). For Hypothesis 2, train LangSplat on the resulting 6-view models by following the [LangSplat README](https://github.com/minghanqin/LangSplat).

## Limitations & next steps

- Camera poses and scale anchors come from COLMAP run on the **full** image set, which is the usual protocol in sparse-view 3DGS papers. A fully sparse pipeline would also need pose estimation from the few views (e.g. DUSt3R/MASt3R).
- Evaluated on two scenes. The 3-view setting has high variance (few held-out views).
- Next: **adaptive fusion** of SfM and depth-lifted points to keep the gain beyond 6 views, metric-depth models (Depth Anything, ZoeDepth), and combining this init with training-time depth losses (DNGaussian, FSGS).

## Team & contributions

| Member | Primary role |
|---|---|
| Suyash Dhir | Depth-lifting pipeline, scale alignment, back-projection, PLY export, 3DGS integration |
| **Aadya Bubber** | **Literature review, introduction, LangSplat pipeline and semantic evaluation (Hypothesis 2), citations** |
| Divyaraj Nakum | View subsampling pipeline, method section, equation derivations, figures |
| Gerald Bowers | Experimental design, preliminary results, 12-view degradation analysis, paper editing |

## Built on

[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Kerbl et al., 2023) · [MiDaS / DPT](https://github.com/isl-org/MiDaS) (Ranftl et al.) · [COLMAP](https://colmap.github.io/) · [LangSplat](https://github.com/minghanqin/LangSplat) (Qin et al., CVPR 2024) · [Tanks and Temples](https://www.tanksandtemples.org/)

## Citation

```bibtex
@misc{bubber2026sparsedepth3dgs,
  title  = {Geometry-Guided Sparse-View {3D} Gaussian Splatting via Monocular Depth Priors},
  author = {Bubber, Aadya and Nakum, Divyaraj and Bowers, Gerald and Dhir, Suyash},
  note   = {EEE 515 course project, Arizona State University},
  year   = {2026}
}
```
