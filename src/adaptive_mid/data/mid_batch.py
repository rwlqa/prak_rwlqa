"""Build the nine-field MID encoder batch using only the observed prefix.

The official MID preprocessing computes two-sided derivatives and may consult an
offline graph with future edges. This module instead uses causal derivatives and
an edge mask formed from current/past positions. Target-centered MID
standardization is otherwise reproduced exactly. Raw coordinates are not
centered by the whole-file mean used in MID process_data.py: that constant can
contain hidden future. MID encoder positions are centered on the current target
position, so a global translation cancels from all encoder input features; the
raw anchor and target positions retain the same global frame for evaluation.
No future label is passed to
the encoder; the y fields are zero placeholders required by its tuple API.
"""
from __future__ import annotations
import numpy as np
import torch
from adaptive_mid.data.causal_context import causal_state, history_at

class CausalContextBuilder:
    def __init__(self, env, hyperparams):
        self.env = env
        self.hyperparams = hyperparams
        self.node_type = env.NodeType.PEDESTRIAN
        self.edge_type = (self.node_type, self.node_type)
        if hyperparams['incl_robot_node'] or hyperparams['use_map_encoding']:
            raise ValueError('Causal builder supports official ETH/UCY pedestrian baseline without robot/map')

    @staticmethod
    def _track_state(rows: np.ndarray, start: int, end: int) -> np.ndarray:
        """Return 8 observed states; missing neighbor observations are zero padded."""
        coords = {int(row[0]): row[2:4] for row in rows if start <= row[0] <= end}
        points = np.zeros((8, 2), dtype=np.float32)
        valid = np.zeros(8, dtype=bool)
        for i, frame in enumerate(range(start, end+1)):
            if frame in coords:
                points[i] = coords[frame]
                valid[i] = True
        # Derivatives only use consecutive observed positions. The target itself
        # must have all eight positions, checked separately in build().
        state = causal_state(points)
        state[~valid] = 0
        for i in range(1, 8):
            if not (valid[i] and valid[i-1]): state[i, 2:4] = 0
            if i < 2 or not (valid[i] and valid[i-1] and valid[i-2]): state[i, 4:6] = 0
        return state

    def _edge_scaling(self, target: np.ndarray, rows: np.ndarray, end: int) -> float:
        """One-sided MID edge-addition filter at the observed endpoint."""
        coords = {int(row[0]): row[2:4] for row in rows if row[0] <= end}
        links=[]
        for lag in (3, 2, 1, 0):
            p=coords.get(end-lag)
            q=target[-1-lag, :2] if lag < 8 else None
            links.append(float(p is not None and q is not None and np.linalg.norm(p-q)<=3.0))
        weights=np.asarray(self.hyperparams['edge_addition_filter'], dtype=float)
        if weights.shape != (4,): raise ValueError('Expected MID four-step edge filter')
        # MID's convolution applies the first filter coefficient to the newest
        # edge; `new_edges[adj_cube == 0] = 0` removes absent current edges.
        return float(min(1.0, np.dot(weights[::-1], links))) if links[-1] else 0.0

    def build(self, window, cutoff: int):
        if cutoff not in (0, 1): raise ValueError('cutoff must be 0 or 1')
        position=history_at(window, cutoff)
        target=causal_state(position)
        end=window.case_id.origin_frame+cutoff
        start=end-7
        state_spec=self.hyperparams['state'][self.node_type]
        _, std=self.env.get_standardize_params(state_spec,self.node_type)
        std=std.copy(); std[:2]=self.env.attention_radius[self.edge_type]
        rel=np.zeros(6,dtype=np.float32); rel[:2]=target[-1,:2]
        target_st=self.env.standardize(target,state_spec,self.node_type,mean=rel,std=std).astype(np.float32)
        neighbors=[]; masks=[]
        for agent, rows in sorted(window.visible_agents.items()):
            if str(agent)==window.case_id.agent_id: continue
            rows=np.asarray(rows)
            rows=rows[rows[:,0]<=end]  # discard even t=1 when cutoff is zero
            if not len(rows) or not np.any(rows[:,0]==end): continue
            scale=self._edge_scaling(target,rows,end)
            if scale <= .01: continue
            neighbor=self._track_state(rows,start,end)
            _, nstd=self.env.get_standardize_params(state_spec,self.node_type)
            nstd=nstd.copy(); nstd[:2]=self.env.attention_radius[self.edge_type]
            # MID preprocessing uses the target current state as a per-timestep
            # neighbor mean, including velocity and acceleration channels.
            neighbor_st=self.env.standardize(neighbor,state_spec,self.node_type,
                                             mean=np.broadcast_to(target[-1],(8,6)),std=nstd).astype(np.float32)
            neighbors.append(torch.from_numpy(neighbor_st))
            masks.append(scale)
        zeros=torch.zeros((1,11,2),dtype=torch.float32)
        return (
            torch.tensor([0],dtype=torch.long),
            torch.from_numpy(target.astype(np.float32))[None],
            zeros,
            torch.from_numpy(target_st)[None],
            zeros.clone(),
            {self.edge_type:[neighbors]},
            {self.edge_type:[torch.tensor(masks,dtype=torch.float32)]},
            None,
            None,
        )
