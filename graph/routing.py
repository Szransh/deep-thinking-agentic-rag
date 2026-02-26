import json
from graph.nodes import get_past_context_str
from agents.policy import policy_agent
from config import config

def route_by_tool(state):
    current_step_index = state["current_step_index"]
    current_step = state["plan"].steps[current_step_index]
    return current_step.tool


def should_continue_node(state):
    current_step_index = state["current_step_index"]
    plan_steps = state["plan"].steps

    if current_step_index >= len(plan_steps):
        return "finish"

    if len(state["past_steps"]) >= config["max_reasoning_iterations"]:
        return "finish"

    history = get_past_context_str(state["past_steps"])
    plan_str = json.dumps([s.dict() for s in plan_steps])

    try:
        decision = policy_agent.invoke({
            "question": state["original_question"],
            "plan": plan_str,
            "history": history
        })

        if decision.next_action == "FINISH":
            return "finish"

    except Exception:
        pass

    return "continue"