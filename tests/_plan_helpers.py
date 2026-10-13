"""Adapters from the pre-Plan call shapes, so assertions written against the
planner's dict and execute()'s keyword form keep reading exactly as before."""
from pipeline.agents.executor import execute
from pipeline.agents.planner import _to_plan
from pipeline.plan import Plan


def plan_view(plan: Plan) -> dict:
    return {
        "intent": plan.intent,
        "steps": [s.as_dict() for s in plan.steps],
        "ok_response": plan.ok_response,
        "already_response": plan.already_response,
        "fail_response": plan.fail_response,
    }


async def execute_legacy(intent, steps, ha, ollama, ok_response="",
                         already_response="", fail_response="", **kwargs) -> str:
    plan = _to_plan({"intent": intent, "steps": steps, "ok_response": ok_response,
                     "already_response": already_response,
                     "fail_response": fail_response})
    return await execute(plan, ha, ollama, **kwargs)
