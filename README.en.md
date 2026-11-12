# Updating Pedestrian Trajectory Forecasts During Diffusion Sampling

Ravil Abdramanov · “My First Scientific Paper” course project · [Русская версия](README.md)

## Abstract

A pedestrian's next position can become known while the model is still generating trajectories. A controller predicts the change in forecast quality for continuation, rollback to a saved state, and restarting. It selects the fastest action within the predicted tolerance. In the reported MID experiment on ETH/UCY, mean latency is 6.6% lower than for a five-step restart. Energy Score is 104.6% of the ten-step reference, within the 105% tolerance. The sharp-turn and large-deviation groups both exceed it.

## Materials

- English paper — [PDF](paper/main_en.pdf), [LaTeX](paper/main_en.tex). Russian paper — [PDF](paper/main_ru.pdf), [LaTeX](paper/main_ru.tex). [Bibliography](paper/references.bib).
- [Abstract](ANNOTATION.en.md), [related work](RELATED_WORK.en.md), [LinkReview](LINKREVIEW.en.md).
- Russian one-slide talk — [PDF](slides/one-slide.pdf), [LaTeX](slides/one-slide.tex). Russian three-slide talk — [PDF](slides/three-slides.pdf), [LaTeX](slides/three-slides.tex). [Speaker notes in Russian](slides/talk.md).
- [Protocol in Russian](docs/PROTOCOL.md), [reported tables](reports/reported/README.md), [figure data](reports/reported/summary.json), [figure script](tools/plot_reported_results.py).
- [Implementation](src/adaptive_mid), [configurations](configs), [Colab notebook](notebooks/colab_experiments.ipynb), [technical verification status](IMPLEMENTATION_STATUS.md).
- [Course templates and submission status in Russian](docs/M1P_SUBMISSION.md).

## How the update works

Frozen MID samples 20 possible trajectories. When a new position arrives, each action receives the updated context and forecasts the remaining 11 positions. The sampler can continue, roll back to a cached state, or restart. The controller predicts the change in Energy Score (ES) for each action and selects the fastest one within the predicted tolerance. A ten-step restart serves as the reference.

In the author's summary after six initial network calls, the proposed method has mean ES of 104.6% and mean latency of 55.6% of the reference. Mean latency is 6.6% below a five-step restart. Both abrupt-motion groups exceed the 105% tolerance against their group references. Isolating the benefit of rollback requires a comparison with a restart-only controller. Run logs, sample sizes, and absolute timings remain to be attached to the summary.

## Running the experiment

Start with the [Colab notebook](notebooks/colab_experiments.ipynb). The notebook fetches a pinned MID revision with the ETH/UCY tracks. Supply compatible MID weights separately. [MID](https://github.com/Gutianpei/MID), [ETH data](https://vision.ee.ethz.ch/datsets.html), [ETH/UCY tracks in MID](https://github.com/Gutianpei/MID/tree/3b61674bd4beb13dbd662ec3b95542911176189d/raw_data).

1. Build the source bundle using the command below. Open the notebook in Colab with a GPU runtime, set `SOURCE_MODE="upload"`, and upload the bundle. For a published checkout, specify `SOURCE_MODE="git"` and pin the commit.
2. Set the checkpoint path or URL in the first configuration cell, or upload the weights when prompted. Select the scene in `FOLD`. The notebook builds inputs from the recordings and saves the source and weight hashes in the run manifest.
3. Select `smoke` for a technical check, `pilot` for an action sweep, or `full` for training, calibration, and evaluation. Test evaluation uses the saved validation specification.
4. Results are stored under `OUTPUT_ROOT`. Enable Drive copying or download stage archives for long runs. To resume, set `RESTORE_RUN_ARCHIVE` and reuse the same `RUN_ID`, source, weights, and configuration.

### CPU checks

```sh
python -m pip install -e '.[dev]'
python -m pytest tests
```

The CPU tests check the implementation. Comparing against the reported numbers requires a run on the actual recordings with compatible MID weights.

## Building the PDFs and source bundle

The PDFs use Tectonic and Liberation fonts. Figure generation requires Matplotlib. Run from the repository root:

```sh
python tools/plot_reported_results.py
(cd paper && tectonic main_ru.tex && tectonic main_en.tex)
(cd slides && tectonic one-slide.tex && tectonic three-slides.tex)
python tools/build_submission_bundle.py --output ../adaptive-mid-github-ready.zip
```
