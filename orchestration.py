"""LangGraph state machine for Aether's bounded research tools."""
from typing import TypedDict
from copy import deepcopy
from langgraph.graph import StateGraph, START, END

class ResearchState(TypedDict):
    remaining: list[str]
    report: dict

def execute_graph(order, report, action):
    allowed={"evidence","portfolio","market"}
    if len(order)!=len(set(order)) or not set(order)<=allowed:
        raise ValueError("Invalid tool plan")
    def dispatch(state):
        return {}
    def route(state):
        return state["remaining"][0] if state["remaining"] else "finish"
    def make_node(name):
        def node(state):
            updated=action(name,deepcopy(state["report"]))
            return {"remaining":state["remaining"][1:],"report":updated}
        return node
    def finish(state):
        r=deepcopy(state["report"])
        r["orchestration"]="langgraph"
        return {"report":r}
    graph=StateGraph(ResearchState)
    graph.add_node("dispatch",dispatch)
    graph.add_node("finish",finish)
    graph.add_edge(START,"dispatch")
    graph.add_conditional_edges("dispatch",route,{n:n for n in sorted(allowed|{"finish"})})
    for name in sorted(allowed):
        graph.add_node(name,make_node(name))
        graph.add_edge(name,"dispatch")
    graph.add_edge("finish",END)
    result=graph.compile().invoke({"remaining":list(order),"report":report})
    return result["report"]
