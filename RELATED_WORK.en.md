# Related work

[Русская версия](RELATED_WORK.md) · [Source-by-source review](LINKREVIEW.en.md)

## Motion forecasting and generation cost

Pedestrian motion has multiple plausible futures. MID samples trajectories conditioned on observed history and interactions with nearby pedestrians. Leapfrog Diffusion starts denoising from a learned initializer and skips part of the schedule. MotionDiffuser models a joint distribution over agents and supports additional guidance at inference time. These papers provide a forecasting backbone, a way to shorten generation, and a way to guide sampling, respectively. [MID](https://openaccess.thecvf.com/content/CVPR2022/html/Gu_Stochastic_Trajectory_Prediction_via_Motion_Indeterminacy_Diffusion_CVPR_2022_paper.html), [Leapfrog Diffusion](https://openaccess.thecvf.com/content/CVPR2023/html/Mao_Leapfrog_Diffusion_Model_for_Stochastic_Trajectory_Prediction_CVPR_2023_paper.html), [MotionDiffuser](https://openaccess.thecvf.com/content/CVPR2023/html/Jiang_MotionDiffuser_Controllable_Multi-Agent_Motion_Prediction_Using_Diffusion_CVPR_2023_paper.html).

## Reusing computation after a new observation

Streaming Diffusion Policy and CL-DiffPhyCon incorporate feedback while generating action sequences. Different time slots in their buffers can be at different noise levels. Diffusion Forcing trains a generator to handle that variation. These papers show how an unfinished sequence can absorb new data. Their outputs are actions to be executed, whereas this study evaluates a distribution over future pedestrian trajectories. [Streaming Diffusion Policy](https://arxiv.org/abs/2406.04806), [CL-DiffPhyCon](https://arxiv.org/abs/2408.03124), [Diffusion Forcing](https://arxiv.org/abs/2407.01392).

RTI-DP uses the previous plan to initialize the next computation. Sequential Flow Matching learns a transport between successive predictive distributions. FlowChain tackles a closely related forecasting problem: it uses normalizing flows to update a trajectory density after a new observation. Our controller receives an intermediate state from the same unfinished run, and the MID weights remain frozen. [RTI-DP](https://arxiv.org/abs/2508.05396), [Sequential Flow Matching](https://arxiv.org/abs/2602.05319), [FlowChain](https://openaccess.thecvf.com/content/ICCV2023/html/Maeda_Fast_Inference_and_Update_of_Probabilistic_Density_Estimation_on_Trajectory_ICCV_2023_paper.html).

## Acceleration, conditioning, and re-noising

DDIM changes the schedule without training a new generator. DPM-Solver speeds up numerical integration for diffusion models. A comparison of reuse therefore needs a fast baseline that starts from the new context, since shorter schedules alone can save time. Two- and five-step restarts provide that comparison in this experiment. [DDIM](https://openreview.net/pdf/d01650b6472e18084dcf272952f04a11ffbd6065.pdf), [DPM-Solver](https://proceedings.neurips.cc/paper_files/paper/2022/hash/260a14acce2a89dad36adc8eefe7c59e-Abstract-Conference.html).

TSDiff refines completed forecasts, while Score-based Data Assimilation conditions trajectories on incomplete or noisy measurements. RePaint and Restart Sampling add noise again during generation. These methods inform the range of possible updates. In this implementation, rollback restores a cached tensor at its saved noise level and drops the time slot whose position is now observed. [TSDiff](https://arxiv.org/abs/2307.11494), [Score-based Data Assimilation](https://arxiv.org/abs/2306.10574), [RePaint](https://arxiv.org/abs/2201.09865), [Restart Sampling](https://arxiv.org/abs/2306.14878).

## Evaluating the decision rule

The controller estimates the difference in Energy Score between each action and a ten-step restart. It then selects the action with the lowest measured latency within the predicted tolerance. A comparison with a direct classifier tests what is gained by predicting the magnitude of the loss. The short restart baseline tests whether switching actions from case to case helps. Isolating the contribution of cached states requires comparing two otherwise matched controllers with different action sets. The paper reports the ETH/UCY results and limitations. [Paper](paper/main_en.pdf), [reported tables](reports/reported/README.md).
