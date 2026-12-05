# Updating Pedestrian Trajectory Forecasts During Diffusion Sampling

Ravil Abdramanov · [Русская версия](README.md)

When a new pedestrian position arrives during sampling, a controller decides how to update the forecast. It estimates the change in Energy Score (ES) for continuing, returning to a saved sampling state, or restarting. It then selects the fastest option whose predicted ES is within tolerance.

In the reported MID experiments on ETH/UCY, mean update latency was 6.6% lower than with a five-step restart. Mean ES was 104.6% of the ten-step restart reference, within the 105% limit. The sharp-turn and large-position-deviation groups exceeded that limit.

## Materials

[English paper](paper/main_en.pdf) · [Three-slide talk in Russian](slides/three-slides.pdf) · [One-slide talk in Russian](slides/one-slide.pdf) · [Results tables](reports/reported/README.md)

## Run the experiment

Open the [notebook in Colab](https://colab.research.google.com/github/rwlqa/prak_rwlqa/blob/main/notebooks/colab_experiments.ipynb) and select a GPU runtime. In the first configuration cell, set `SOURCE_MODE="git"` and pin a published commit in `SOURCE_COMMIT`. Supply compatible MID weights separately. Use `RUN_MODE="smoke"` for a first run or `full` to train the controller, calibrate it on the validation set, and evaluate it on the test set.

[Notebook source](notebooks/colab_experiments.ipynb) · [Protocol in Russian](docs/PROTOCOL.md) · [Code](src/adaptive_mid) · [Configurations](configs)
