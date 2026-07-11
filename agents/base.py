"""Abstract base class for all FinanceAI agents.

Defines the mandatory contract that every specialized agent must fulfill.
Applying the Interface Segregation and Single Responsibility principles
from SOLID, each concrete agent implements exactly one ``execute`` method
and carries one domain responsibility.

Design rules:
    * Agents MUST NOT import from other agents.
    * Agents MUST NOT hold stateful references to other agents.
    * All inter-agent communication is mediated by the service layer.
    * No LLM calls are allowed in Sprint 3 — mocked logic only.

Example::

    class MyAgent(BaseAgent):
        def execute(self, data: str) -> str:
            return data.upper()
"""

from abc import ABC, abstractmethod
from typing import Any


class BaseAgent(ABC):
    """Abstract contract for all FinanceAI specialized agents.

    Every concrete agent must implement :meth:`execute`, which accepts
    whatever input data the agent requires and returns a typed result.
    The generic ``Any`` typing here is intentional: concrete subclasses
    should override the signature with precise domain types for
    static-analysis correctness.

    Example::

        agent = ResearcherAgent()
        result = agent.execute("Petrobras")
    """

    @abstractmethod
    def execute(self, data: Any) -> Any:
        """Run the agent's core processing logic.

        Args:
            data: Agent-specific input. Concrete agents narrow this type.

        Returns:
            Agent-specific output. Concrete agents narrow this type.
        """
