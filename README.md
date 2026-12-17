# Reconstructing a duck with Depth Anything 3

**Task 3 · Group B · DA3 vs VGGT**  
DA3 experiments from slides 2–9 and the duck appendix. The group’s VGGT benchmarks use other scenes and are outside this submission.

[Seven-page report](report/DA3_results.pdf) · [Nine configurations](report/experiments.csv) · [Input frames](dataset/contact_sheet.jpg) · [Reference selection](reference/summary.csv)

On this clip, **GIANT at 756 px with 10 views** gave the lowest median reprojection error. Increasing the long edge to 1008 px raised the error to 14.69 px. BASE at 1008 px used about 45% less peak GPU memory than GIANT at 756 px.

| Model · long edge | Before ICP | After ICP | Median time | Peak allocated |
|---|---:|---:|---:|---:|
| BASE · 1008 | 16.70 px | 15.54 px | 0.544 s | 5.97 GiB |
| GIANT · 756 | 12.52 px | 11.45 px | 1.005 s | 10.81 GiB |

![Side views of filtered and aligned point clouds](report/07_clouds.png)

## How to read the results

The 5-, 10- and 20-view sets share five frames from one video. For each visible landmark, we back-project its annotated pixel using predicted depth and project it into another camera. We measure the distance to the target annotation in original-image pixels. The median covers 36 directed pairs, 12 each for the right eye, beak tip and tail tip. These pairs share observations. The metric measures cross-view consistency without 3D ground truth.

The table uses three timed runs after warmup on an NVIDIA L40S, including preprocessing, inference and conversion to CPU arrays. The original BASE 504 runs E1–E3 used API timing. See [timings](report/timings.csv) and the scope column in the configuration table. SAM 2 masks and multi-view filtering isolate the duck. ICP holds the first view fixed for up to 20 iterations. Gaps remain under the duck.

### Why the reference frame matters

In a separate CPU FP32 test with BASE 504 and 20 views, automatic selection chose frame 16 (77.78 px). Frame 05 scored best among 20 forced choices (18.52 px). We selected it on the evaluation clip, so this is exploratory. The GPU and CPU runs use different precision.

![Original photographs beside automatic and forced reference reconstructions](reference/comparison.jpg)

## Review without a GPU

Run `python verify.py` from this directory with standard Python 3 to recompute the reported medians from the exported measurements. The [report notebook](06_Final_Results.ipynb) reads the archived tables and figures by default. All notebooks and landmark labels are in English.

For Jupyter, use Python 3.12 and run the following from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

## Repeat the experiments

The 20 JPEGs, sampling manifest and manual annotations are included. Model weights, prediction arrays, raw video and interactive point clouds are excluded. The optional 40-view extension requires the original video. Use a CUDA environment with compatible PyTorch and torchvision for notebooks 02 and 04. Install the upstream projects at the revisions used for this work.

```bash
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
git -C Depth-Anything-3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
python -m pip install -e ./Depth-Anything-3 -r requirements.txt
git clone https://github.com/facebookresearch/sam2.git
git -C sam2 checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
python -m pip install -e ./sam2
```

Download the [SAM 2.1 Tiny checkpoint](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt) into `sam2/checkpoints/`. DA3 downloads its pretrained weights from Hugging Face on first use.

1. **01 Dataset** checks the nested frame sets. Keep the supplied annotations for comparable results.
2. **02 Run Experiments** previews tasks. Set RUN_GPU to True and run the stages below in order. Keep 10 chosen frames and three repeats. Matching runs are reused.

   | STAGE | CHOSEN_MODEL | Purpose |
   |---|---|---|
   | frames | BASE | 5, 10 and 20 views at 504 |
   | size | BASE | BASE, LARGE and GIANT at 504 |
   | resolution | BASE | 504, 756 and 1008 |
   | resolution | GIANT | 504, 756 and 1008 |

3. **03 Evaluation** computes landmark errors and compares point clouds.
4. **04 Refinement** runs twice. Use the default BASE 1008 selection, then change the INDEX query to GIANT and 756. Inspect the prompt box and masks before export.
5. **05 Fusion** aligns the two filtered reconstructions.
6. **06 Final Results** with REBUILD enabled uses the latest successful run per setting and writes to `results/final/`. Keep the same GPU throughout. The narrative and figure captions describe the original experiment. Compare new measurements against `report/`.

For the separate CPU sweep, install DA3 as above and run `python reference/run.py 0 1` followed by `python reference/check.py` in a fresh copy. The first script creates 21 arrays and refuses to overwrite them. The second regenerates the reference tables and image using the supplied display masks. The archived same_as_previous column compares against an earlier local sweep and is blank when those arrays are absent.
