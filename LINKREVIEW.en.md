# Source-by-source review

[Русская версия](LINKREVIEW.md) · [Related work](RELATED_WORK.en.md) · [BibTeX](paper/references.bib)

A curated collection of 44 papers relevant to the project. Titles, authors, and dates of the original 40 preprints were checked against their arXiv records. The bibliography uses published records for MID, Leapfrog Diffusion, MotionDiffuser, DDIM, DPM-Solver, and Consistency Models. The collection adds FlowChain, the original Energy Score reference, and two pedestrian data papers. Each note describes the paper’s connection to this project. Code links come from the existing collection and were not executed for this review.

## Streaming updates and feedback

**[1] Streaming Diffusion Policy: Fast Policy Synthesis with Variable Noise Diffusion Models** (Høeg et al., 2024). Updates a partially denoised action buffer from new observations. This is a control analogue of reusing unfinished sampling. [Primary source](https://arxiv.org/abs/2406.04806).

**[2] CL-DiffPhyCon: Closed-loop Diffusion Control of Complex Physical Systems** (Wei et al., 2024). Uses different noise levels across physical times. Asynchronous denoising incorporates feedback while computing future controls. [Primary source](https://arxiv.org/abs/2408.03124), [GitHub](https://github.com/AI4Science-WestlakeU/CL_DiffPhyCon).

**[3] Accelerated Sequential Flow Matching: A Bayesian Filtering Perspective** (Huang et al., 2026). Learns transport from one predictive distribution to the next. It provides an alternative to reusing an individual intermediate MID tensor. [Primary source](https://arxiv.org/abs/2602.05319), [GitHub](https://github.com/Graph-COM/Sequential_Flow_Matching).

**[4] Real-Time Iteration Scheme for Diffusion Policy** (Duan et al., 2025). Uses a previous action sequence to initialize a new computation. This warm start differs from resuming the same unfinished run. [Primary source](https://arxiv.org/abs/2508.05396).

**[5] Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion** (Chen et al., 2024). Trains sequence denoising at different noise levels across elements. That supports flexible schedules, while the MID experiment keeps the generator fixed. [Primary source](https://arxiv.org/abs/2407.01392).

**[6] Real-Time Execution of Action Chunking Flow Policies** (Black et al., 2025). Generates the next action chunk during execution and aligns the boundary. It helps distinguish computation latency from execution latency. [Primary source](https://arxiv.org/abs/2506.07339).

**[7] Reactive Diffusion Policy: Slow-Fast Visual-Tactile Policy Learning for Contact-Rich Manipulation** (Xue et al., 2025). Combines slow visual planning with fast visual-tactile correction. It improves responsiveness by placing the expensive generator in a slower loop. [Primary source](https://arxiv.org/abs/2503.02881).

**[8] FA-RDP: A Frequency-Adaptive Reactive Diffusion Policy for Contact-Rich Manipulation** (Zhuo et al., 2026). Adjusts update frequency and sampling steps to action ambiguity. It offers a related form of adaptive budgeting for contact-rich robotics. [Primary source](https://arxiv.org/abs/2607.28596).

## Trajectory forecasting and planning

**[9] Stochastic Trajectory Prediction via Motion Indeterminacy Diffusion** (Gu et al., 2022). Forecasts pedestrian trajectories from history and interactions. It is the frozen backbone shared by all update actions. [Primary source](https://openaccess.thecvf.com/content/CVPR2022/html/Gu_Stochastic_Trajectory_Prediction_via_Motion_Indeterminacy_Diffusion_CVPR_2022_paper.html), [GitHub](https://github.com/gutianpei/MID).

**[10] Leapfrog Diffusion Model for Stochastic Trajectory Prediction** (Mao et al., 2023). A learned initializer skips part of denoising. The MID experiment uses a shorter schedule with the original generator weights. [Primary source](https://openaccess.thecvf.com/content/CVPR2023/html/Mao_Leapfrog_Diffusion_Model_for_Stochastic_Trajectory_Prediction_CVPR_2023_paper.html), [GitHub](https://github.com/MediaBrain-SJTU/LED).

**[11] MotionDiffuser: Controllable Multi-Agent Motion Prediction using Diffusion** (Jiang et al., 2023). Models joint agent futures and guides generation with additional conditions. It helps distinguish inter-agent dependence from reuse of computation. [Primary source](https://openaccess.thecvf.com/content/CVPR2023/html/Jiang_MotionDiffuser_Controllable_Multi-Agent_Motion_Prediction_Using_Diffusion_CVPR_2023_paper.html).

**[41] Fast Inference and Update of Probabilistic Density Estimation on Trajectory Prediction** (Maeda and Ukita, 2023). FlowChain uses normalizing flows to update a trajectory density quickly after a new observation. It tackles a close forecasting problem with a different update model. [Primary source](https://openaccess.thecvf.com/content/ICCV2023/html/Maeda_Fast_Inference_and_Update_of_Probabilistic_Density_Estimation_on_Trajectory_ICCV_2023_paper.html).

**[12] DiffTraj: Generating GPS Trajectory with Diffusion Probabilistic Model** (Zhu et al., 2023). Generates synthetic GPS trajectories. It provides a diffusion representation of trajectories for a different task. [Primary source](https://arxiv.org/abs/2304.11582).

**[13] Diffusion-Based Planning for Autonomous Driving with Flexible Guidance** (Zheng et al., 2025). Uses guided diffusion for autonomous-driving planning. A plan's suitability calls for different criteria from a pedestrian forecast distribution. [Primary source](https://arxiv.org/abs/2501.15564).

**[14] Planning with Diffusion for Flexible Behavior Synthesis** (Janner et al., 2022). Generates behavior subject to task goals and constraints. It shows how trajectory conditions can be imposed during generation. [Primary source](https://arxiv.org/abs/2205.09991).

**[15] Is Conditional Generative Modeling all you need for Decision-Making?** (Ajay et al., 2022). Frames decision-making as conditional generation from a desired outcome. Evaluation depends on the behavior that is executed. [Primary source](https://arxiv.org/abs/2211.15657).

**[16] AdaptDiffuser: Diffusion Models as Adaptive Self-evolving Planners** (Liang et al., 2023). Fine-tunes a planner on selected synthetic trajectories. It adapts the generator weights, while the MID controller acts on a single run. [Primary source](https://arxiv.org/abs/2302.01877).

**[17] Diffusion Policy: Visuomotor Policy Learning via Action Diffusion** (Chi et al., 2023). Generates action sequences from observations. It underlies several streaming and reactive control methods. [Primary source](https://arxiv.org/abs/2303.04137).

**[18] DiffPhyCon: A Generative Approach to Control Complex Physical Systems** (Wei et al., 2024). Generates state and control trajectories in physical systems. It is a reference point for the closed-loop CL-DiffPhyCon variant. [Primary source](https://arxiv.org/abs/2407.06494), [GitHub](https://github.com/AI4Science-WestlakeU/diffphycon).

## Conditioning on observations

**[19] CSDI: Conditional Score-based Diffusion Models for Probabilistic Time Series Imputation** (Tashiro et al., 2021). Imputes missing time-series values from observed entries. It provides a reference for distributions conditioned on partial observations. [Primary source](https://arxiv.org/abs/2107.03502), [GitHub](https://github.com/ermongroup/CSDI).

**[20] Autoregressive Denoising Diffusion Models for Multivariate Probabilistic Time Series Forecasting** (Rasul et al., 2021). Uses diffusion in an autoregressive forecast. Forecast time steps are generated one by one, while MID denoises the horizon jointly. [Primary source](https://arxiv.org/abs/2101.12072).

**[21] Non-autoregressive Conditional Diffusion Models for Time Series Prediction** (Shen and Kwok, 2023). Generates the future segment of a time series jointly. It informs the comparison of conditioning schemes based on observed history. [Primary source](https://arxiv.org/abs/2306.05043).

**[22] Score-based Data Assimilation** (Rozet and Louppe, 2023). Conditions trajectories on incomplete or noisy measurements. The observation model is specified separately from generator training. [Primary source](https://arxiv.org/abs/2306.10574).

**[23] Diffusion-based Time Series Imputation and Forecasting with Structured State Space Models** (Alcaraz and Strodthoff, 2022). Uses structured state spaces for diffusion-based imputation and forecasting. Its contribution concerns the temporal architecture. [Primary source](https://arxiv.org/abs/2208.09399), [GitHub](https://github.com/AI4HealthUOL/SSSD).

**[24] Predict, Refine, Synthesize: Self-Guiding Diffusion Models for Probabilistic Time Series Forecasting** (Kollovieh et al., 2023). Conditions at inference time and refines existing forecasts. The aim is related, with a completed forecast as the starting point. [Primary source](https://arxiv.org/abs/2307.11494), [GitHub](https://github.com/amazon-science/unconditional-time-series-diffusion).

## Re-noising and inverse problems

**[25] Restart Sampling for Improving Generative Processes** (Xu et al., 2023). Adds noise again and integrates backward. The project rollback restores a saved state at its original noise level. [Primary source](https://arxiv.org/abs/2306.14878), [GitHub](https://github.com/Newbeeer/diffusion_restart_sampling).

**[26] Solving Diffusion Inverse Problems with Restart Posterior Sampling** (Ahmed and Makin, 2025). Applies restarts to diffusion inverse problems. It provides a comparison point for matching samples to measurements. [Primary source](https://arxiv.org/abs/2511.20705).

**[27] RePaint: Inpainting using Denoising Diffusion Probabilistic Models** (Lugmayr et al., 2022). Alternates re-noising and denoising for image inpainting. It illustrates resampling part of an output under a fixed observed region. [Primary source](https://arxiv.org/abs/2201.09865).

**[28] Diffusion Posterior Sampling for General Noisy Inverse Problems** (Chung et al., 2022). Incorporates measurements into diffusion sampling through an approximate posterior update. It informs problems with an explicit measurement model. [Primary source](https://arxiv.org/abs/2209.14687), [GitHub](https://github.com/DPS2022/diffusion-posterior-sampling).

**[29] Denoising Diffusion Restoration Models** (Kawar et al., 2022). Solves linear inverse problems with a pretrained diffusion model. The point of contact is conditioning on observations at inference time. [Primary source](https://arxiv.org/abs/2201.11793).

## Faster sampling

**[30] Denoising Diffusion Implicit Models** (Song et al., 2021). Changes the denoising schedule while retaining the weights. The experiment uses its deterministic variant for every action. [Primary source](https://openreview.net/pdf/d01650b6472e18084dcf272952f04a11ffbd6065.pdf).

**[31] DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps** (Lu et al., 2022). Accelerates numerical integration of the diffusion ODE. It provides a distinct source of speedup under a fixed condition. [Primary source](https://proceedings.neurips.cc/paper_files/paper/2022/hash/260a14acce2a89dad36adc8eefe7c59e-Abstract-Conference.html).

**[32] DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models** (Lu et al., 2022). Adapts a fast solver to guided generation. The experiment holds the numerical method constant across actions. [Primary source](https://arxiv.org/abs/2211.01095).

**[33] UniPC: A Unified Predictor-Corrector Framework for Fast Sampling of Diffusion Models** (Zhao et al., 2023). Uses a predictor–corrector scheme to accelerate generation. Its corrector addresses numerical integration under a given context. [Primary source](https://arxiv.org/abs/2302.04867), [GitHub](https://github.com/wl-zhao/UniPC).

**[34] Consistency Models** (Song et al., 2023). Supports one- or few-step generation after separate training or distillation. It is an alternative to shortening the MID schedule. [Primary source](https://proceedings.mlr.press/v202/song23a.html).

**[35] Progressive Distillation for Fast Sampling of Diffusion Models** (Salimans and Ho, 2022). Moves work from inference to training through progressive distillation. That training cost matters in method comparisons. [Primary source](https://arxiv.org/abs/2202.00512).

**[36] Elucidating the Design Space of Diffusion-Based Generative Models** (Karras et al., 2022). Separates parameterization, noise scheduling, and numerical sampling. It helps identify which parts of generation are held fixed when comparing decision rules. [Primary source](https://arxiv.org/abs/2206.00364).

## Foundations, metric, and data

**[37] Denoising Diffusion Probabilistic Models** (Ho et al., 2020). Defines a forward noising process and a learned reverse process. The project uses states between initial noise and a completed trajectory. [Primary source](https://arxiv.org/abs/2006.11239), [GitHub](https://github.com/hojonathanho/diffusion).

**[38] Score-Based Generative Modeling through Stochastic Differential Equations** (Song et al., 2020). Connects continuous-time diffusion with a probability flow. It provides a basis for comparing solvers under a fixed condition. [Primary source](https://arxiv.org/abs/2011.13456).

**[39] Flow Matching for Generative Modeling** (Lipman et al., 2022). Learns a velocity field that transports distributions. It underlies the sequential transport in Sequential Flow Matching. [Primary source](https://arxiv.org/abs/2210.02747).

**[40] Classifier-Free Diffusion Guidance** (Ho and Salimans, 2022). Combines conditional and unconditional estimates to guide sampling. Guidance strength changes the output distribution and calls for its own quality evaluation. [Primary source](https://arxiv.org/abs/2207.12598).

**[42] Strictly Proper Scoring Rules, Prediction, and Estimation** (Gneiting and Raftery, 2007). Defines Energy Score for multivariate probabilistic forecasts. The experiment applies it to the joint vector of eleven two-dimensional positions. [Primary source](https://doi.org/10.1198/016214506000001437).

**[43] You'll Never Walk Alone: Modeling Social Behavior for Multi-Target Tracking** (Pellegrini et al., 2009). Introduces BIWI/ETH pedestrian recordings in work on interaction-aware tracking. The recordings supply observations and realized futures for forecasting. [Primary source](https://www.research-collection.ethz.ch/entities/publication/d9c41b53-a4cf-45c8-b438-3c1f3098c3e8).

**[44] Crowds by Example** (Lerner et al., 2007). Publishes real motion examples for crowd modeling. The UCY recordings are part of the ETH/UCY pedestrian benchmark used here. [Primary source](https://diglib.eg.org/items/1cf9547e-9e21-4cd1-b327-cf98d1abc8d3).
