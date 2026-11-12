"""Read MID raw ETH/UCY tracks without computing derivatives from future frames."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from adaptive_mid.contracts import CaseId

@dataclass(frozen=True)
class RawSequence:
    source: str
    fold: str
    rows: np.ndarray   # frame, agent, x, y; original coordinate units

@dataclass(frozen=True)
class Window:
    case_id: CaseId
    history: np.ndarray
    observation: np.ndarray
    truth: np.ndarray
    visible_agents: dict[int, np.ndarray]

def read_track(path: str | Path, fold: str) -> RawSequence:
    path=Path(path)
    rows=np.loadtxt(path,ndmin=2)
    if rows.ndim != 2 or rows.shape[1] != 4 or not np.isfinite(rows).all():
        raise ValueError(f'Invalid MID raw track: {path}')
    rows=rows.astype(np.float64,copy=True)
    rows[:,0]=np.floor_divide(rows[:,0].astype(np.int64),10)
    # MID applies 0.6 to held-out ETH only. Keep scale explicit before any centering.
    if fold == 'eth' and path.parent.name == 'test': rows[:,2:]*=.6
    return RawSequence(str(path),fold,rows)

def windows(seq: RawSequence):
    rows=seq.rows
    for agent in np.unique(rows[:,1]).astype(int):
        track=rows[rows[:,1]==agent]
        track=track[np.argsort(track[:,0])]
        by_frame={int(r[0]):r[2:].copy() for r in track}
        for origin in sorted(by_frame):
            frames=range(origin-7,origin+13)
            if not all(f in by_frame for f in frames): continue
            history=np.stack([by_frame[f] for f in range(origin-7,origin+1)])
            observation=by_frame[origin+1]
            truth=np.stack([by_frame[f] for f in range(origin+2,origin+13)])
            visible={int(a): np.array([r for r in rows if int(r[1])==a and r[0]<=origin+1]) for a in np.unique(rows[:,1])}
            yield Window(CaseId(seq.fold,seq.source,Path(seq.source).stem,str(agent),origin),history,observation,truth,visible)
