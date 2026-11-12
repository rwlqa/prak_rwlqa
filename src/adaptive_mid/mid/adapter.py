"""Frozen MID encoder and denoiser access with inference-mode context encoding."""
import torch
from adaptive_mid.mid.integration import integrate_velocity

class MidAdapter:
    def __init__(self, model, env, hyperparams, node_type=None):
        self.model=model
        self.model.diffusion.eval().requires_grad_(False)
        self.model.encoder.model_registrar.model_dict.eval().requires_grad_(False)
        self.env=env
        self.hyperparams=hyperparams
        self.node_type=node_type or env.NodeType.PEDESTRIAN
        self.var_sched=model.diffusion.var_sched

    @torch.inference_mode()
    def encode(self,batch):
        # Trajectron.get_latent hardcodes ModeKeys.TRAIN and therefore enables
        # dropout even under model.eval(). Use the same encoder weights through
        # its documented obtain_encoded_tensors(PREDICT) path instead.
        from models.encoders.model_utils import ModeKeys
        first,x,y,x_st,y_st,neighbors,edge_values,robot,map_tensor=batch
        device=next(self.model.diffusion.parameters()).device
        node=self.model.encoder.node_models_dict[self.node_type]
        z,*_=node.obtain_encoded_tensors(
            mode=ModeKeys.PREDICT, inputs=x.to(device), inputs_st=x_st.to(device),
            labels=y.to(device), labels_st=y_st.to(device),
            first_history_indices=first.to(device), neighbors=neighbors,
            neighbors_edge_value=edge_values, robot=robot, map=map_tensor)
        return z

    @torch.inference_mode()
    def predict_noise(self,x,level,context):
        beta=self.var_sched.betas[level].expand(x.shape[0])
        return self.model.diffusion.net(x,beta=beta,context=context)

    def integrate(self,velocity,anchor):
        return integrate_velocity(velocity,anchor)
