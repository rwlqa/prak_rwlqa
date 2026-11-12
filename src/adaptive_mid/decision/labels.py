"""Paired action labels: each delta uses the same case and fresh10 seed."""
from collections import defaultdict

def paired_deltas(rows):
    grouped=defaultdict(dict)
    for row in rows:
        if row.get('status')=='ok':
            key=(row['case_id'],row['seed'],row['checkpoint'])
            grouped[key][row['action']]=row
    for key, actions in grouped.items():
        ref=actions.get('fresh_10')
        if ref is None: continue
        for action,row in actions.items():
            yield {'case_id':key[0],'seed':key[1],'checkpoint':key[2],
                   'action':action,'delta':row['quality']-ref['quality']}
