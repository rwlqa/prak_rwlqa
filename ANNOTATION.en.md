# Updating Pedestrian Trajectory Forecasts During Diffusion Sampling

Ravil Abdramanov · [Русская версия](ANNOTATION.md)

A pedestrian's next position can become known while the model is still generating trajectories. A controller predicts the change in forecast quality for continuation, rollback to a saved state, and restarting. It selects the fastest action within the predicted tolerance. In the reported MID experiment on ETH/UCY, mean latency is 6.6% lower than for a five-step restart. Energy Score is 104.6% of the ten-step reference, within the 105% tolerance. The sharp-turn and large-deviation groups both exceed it.

**Keywords.** Pedestrian trajectory prediction, diffusion models, forecast updating, update latency.
