import torch
from adaptive_mid.contracts import ActionSpec, ActionResult, SampleTrace
from adaptive_mid.mid.integration import integrate_velocity

FRESH = {2:(100,50,0), 5:(100,80,60,40,20,0), 10:tuple(range(100,-1,-10))}
ORDER = ("continue", "rollback_2", "rollback_4", "fresh_2", "fresh_5", "fresh_10")

class ActionRegistry:
    def available(self, trace: SampleTrace, checkpoint_nfe: int) -> tuple[ActionSpec, ...]:
        if checkpoint_nfe not in (4,6,8) or trace.schedule != FRESH[10]:
            raise ValueError("Unsupported checkpoint or initial schedule")
        result = []
        for name, back in (("continue",0),("rollback_2",2),("rollback_4",4)):
            source = checkpoint_nfe-back
            if source > 0 and trace.schedule[source] in trace.states:
                sched = trace.schedule[source:]
                result.append(ActionSpec(name, source, sched, len(sched)-1, "reuse"))
        result += [ActionSpec(f"fresh_{n}", None, levels, n, "fresh") for n,levels in FRESH.items()]
        return tuple(result)

def execute_action(action: ActionSpec, trace: SampleTrace, new_context: torch.Tensor,
                   anchor: torch.Tensor, sampler, generator: torch.Generator) -> ActionResult:
    if action.kind == "reuse":
        state = trace.at_nfe(action.source_nfe)
        x = state.x[:,:,1:12,:].clone()
        level = state.level
    else:
        b,k,_,d = trace.at_nfe(0).x.shape
        x = torch.randn((b,k,11,d), device=new_context.device, dtype=new_context.dtype, generator=generator)
        level = 100
    output = sampler.run(new_context, action.schedule, x)
    positions = integrate_velocity(output.states[0].x, anchor)
    return ActionResult(action.name, positions, output.nfe, trace.nfe, level)
