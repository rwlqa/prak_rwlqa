from adaptive_mid.decision.actions import ORDER

def select_action(available, predicted_delta: dict[str,float], measured_cost: dict[str,float], epsilon: float, margin: float):
    candidates=[a for a in available if a.name in predicted_delta and a.name in measured_cost and
                predicted_delta[a.name]+margin <= epsilon]
    if not candidates: return next(a for a in available if a.name == 'fresh_10')
    return min(candidates,key=lambda a:(measured_cost[a.name],ORDER.index(a.name)))
