"""Reproduce quality–latency frontier from ledger rows."""
from pathlib import Path
from adaptive_mid.experiment.pipeline import summarize_by_method

def frontier(rows,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ok=[r for r in rows if r.get('status')=='ok']
    if not ok: raise ValueError('No successful rows to plot')
    summary=summarize_by_method(ok)
    fig,ax=plt.subplots(figsize=(7,5))
    for name,values in summary.items():
        ax.scatter(values['latency_ms'],values['quality'],label=name)
        ax.annotate(name,(values['latency_ms'],values['quality']),xytext=(3,3),textcoords='offset points',fontsize=7)
    ax.set(xlabel='Full post-update latency (ms)',ylabel='Joint energy score',title='Adaptive MID frontier')
    ax.grid(alpha=.3)
    fig.tight_layout(); output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,dpi=160); plt.close(fig)
    return output
