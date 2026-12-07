"""Agent contract: run(state) -> state. Same shape as a LangGraph node, so wiring later is a one-liner."""


class Agent:
    name = "agent"

    def run(self, state: dict) -> dict:
        raise NotImplementedError

    __call__ = run
