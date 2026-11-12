# Adaptive MID implementation status

Updated 2026-11-12. This is code for the accepted course research protocol, not a claim of measured scientific benefit.

## Reported experimental summary

The author subsequently supplied numerical experiment tables, now transcribed in [reports/reported](reports/reported/README.md). Raw Colab logs and manifests are pending. The local verification notes below describe checks performed during implementation; they do not independently reproduce or invalidate the author's reported runs.

## Implemented

- Installable `adaptive_mid` package; raw ETH/UCY track windows, source-recording split before windows, causal eight-position MID batch with prefix-only derivatives, neighbors, edge masks, and target-relative standardization.
- Frozen official MID loader with strict checkpoint state check; inference-mode encoder and denoiser adapter; on-device deterministic DDIM sampler; 12-to-11 state slicing; continue, saved rollback_2/4, and fresh_2/5/10; `dt=0.4` integration matching official SingleIntegrator.
- Joint 11-position energy score (biased V-statistic including diagonal sample pairs), minADE/minFDE, paired train labels, action-conditioned loss MLP, direct classifier, validation cost/epsilon/margin calibration, and fresh10 fallback.
- B1–B4 runners, runtime gates, full post-observation timing, failure ledger, source-group bootstrap intervals, plots, stress groups, frozen test spec, atomic manifest-bound shards, and resumable optimizer/scheduler/RNG training checkpoints.
- Colab notebook that exposes all stages, upload or pinned source checkout, raw data, user-supplied checkpoint, optional Drive persistence, resume archive, and export.

## Tested here

- CPU tests for DDIM/action semantics, energy score, integration, source split, causal suffix mutation and translation invariance, artifact checksum/restart rejection.
- Synthetic end-to-end CPU execution of B1/B2/train labels/validation labels/controller training/calibration/B3/B4 with a controlled denoiser. This is an execution test only.
- Ran the local pytest suite with CPU dependencies and the official MID source checkout. All 13 tests passed, including the encoder contract test. Validated notebook structure and compiled all code cells.

## Not run / externally dependent

- A compatible ETH/UCY MID checkpoint was not present locally. The official MID repository README documents training and evaluation but provides no verified pretrained checkpoint download. The notebook accepts a checkpoint file or a user-provided URL, records SHA256, and validates strict compatibility.
- Real checkpoint loading, GPU B1–B4, Colab package installation and runtime compatibility, timings, model quality, and scientific gates are **NOT RUN**. Those checks do not establish study results; the separately supplied summary has its own provenance.
- Exact dependency versions for a Colab lock cannot honestly be frozen until a real checkpoint runs in the target Colab runtime. `pip freeze`, Python, CUDA, checkpoint and code hashes are captured in the run manifest.

MID source commit inspected: `3b61674bd4beb13dbd662ec3b95542911176189d`. Its `process_data.py` centers a full file and computes two-sided derivatives. Our context builder uses relative positions, prefix-only derivatives and a new graph; it does not consume offline `.pkl` or those future-aware derivative fields.

## Checkpoint search (2026-11-12)

Checked the [official MID repository](https://github.com/Gutianpei/MID) README, repository file listing, and [releases](https://github.com/Gutianpei/MID/releases). The README describes how to train/evaluate a checkpoint, but does not link pretrained weights; GitHub shows no releases. A [third-party reimplementation](https://github.com/djdhawal/ddpm-trajectory-prediction) mentions local checkpoints in its documentation, but its public repository file listing does not expose them, and its modified architecture has not been checked against this project's official-MID loader. Search results did not yield a verified compatible ETH/UCY checkpoint. Do not substitute unrelated trajectory models or assume that a third-party checkpoint matches the official `encoder`/`ddpm` state contract.
