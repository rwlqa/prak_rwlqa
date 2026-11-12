"""Prefix-only finite differences; unavailable neighbor positions are masked."""
import numpy as np

def causal_state(positions: np.ndarray, dt: float=.4):
    positions=np.asarray(positions,dtype=np.float32)
    if positions.shape!=(8,2) or not np.isfinite(positions).all(): raise ValueError('Eight finite positions required')
    v=np.zeros_like(positions); v[1:]=np.diff(positions,axis=0)/dt
    a=np.zeros_like(v); a[2:]=np.diff(v[1:],axis=0)/dt
    return np.concatenate((positions,v,a),axis=-1)

def history_at(window,cutoff):
    if cutoff==0: return window.history.copy()
    if cutoff==1: return np.concatenate((window.history[1:],window.observation[None]),axis=0)
    raise ValueError('cutoff must be 0 or 1')

def neighbor_graph(window,cutoff,radius=3.0):
    history=history_at(window,cutoff)
    frame=window.case_id.origin_frame+cutoff
    neighbors={}
    for agent,rows in window.visible_agents.items():
        if str(agent)==window.case_id.agent_id: continue
        present=rows[rows[:,0]==frame]
        if len(present)==1 and np.linalg.norm(present[0,2:]-history[-1]) <= radius:
            neighbors[agent]=present[0,2:].copy()
    return neighbors
