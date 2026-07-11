"""Analyst Agent — Sprint 3: Specialized Agents.

Responsibility (Single Responsibility Principle):
    Interpret structured :class:`~domain.schemas.FinancialData` and produce
    a rule-based :class:`~domain.schemas.FinancialAnalysis`.

Design decisions:
    * Pure Python logic — no LLM, no external services, no network calls.
    * Deterministic: the same input always produces the same output.
    * All thresholds are defined as named constants for readability and
      easy future tuning.
    * Does NOT import from any other agent.

Financial logic (simplified for Sprint 3):
    * Liquidity = profit / revenue ratio.
    * Profitability = net margin.
    * Debt level = debt vs equity comparison.

Example::

    from agents.analyst_agent import AnalystAgent
    from domain.schemas import FinancialData

    agent = AnalystAgent()
    data = FinancialData(company="Petrobras", revenue="500", profit="120",
                         debt="80", equity="300")
    analysis = agent.execute(data)
    print(analysis.debt_level)  # "Saudável"
"""

from domain.schemas import FinancialAnalysis, FinancialData
from infrastructure.logger import get_logger
from agents.base import BaseAgent

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Analysis thresholds
# ---------------------------------------------------------------------------

_HIGH_MARGIN_THRESHOLD: float = 0.20       # net profit / revenue ≥ 20 % → high
_MODERATE_MARGIN_THRESHOLD: float = 0.08   # net profit / revenue ≥  8 % → moderate

_HIGH_LIQUIDITY_THRESHOLD: float = 0.25    # profit / revenue ≥ 25 % → high liquidity
_MOD_LIQUIDITY_THRESHOLD: float = 0.10     # profit / revenue ≥ 10 % → moderate


def _parse_currency(value: str | None) -> float:
    """Convert a free-text currency string to a float magnitude.

    Handles common Brazilian Portuguese formats:
        * ``"R$ 502,3 bilhões"``  →  502.3
        * ``"R$ 83,1 bilhões"``   →   83.1
        * ``"Dados não disponíveis"`` →  0.0

    Args:
        value: Free-text financial figure or ``None``.

    Returns:
        Numeric value extracted from the string, or ``0.0`` on failure.
    """
    if not value:
        return 0.0
    try:
        # Strip non-numeric characters except comma and period
        cleaned = (
            value.replace("R$", "")
            .replace("bilhões", "")
            .replace("bilhão", "")
            .replace("milhões", "")
            .replace("milhão", "")
            .replace(" ", "")
            .replace(".", "")   # thousands separator in pt-BR
            .replace(",", ".")  # decimal separator in pt-BR
            .strip()
        )
        return float(cleaned)
    except (ValueError, AttributeError):
        return 0.0


class AnalystAgent(BaseAgent):
    """Agent responsible for rule-based financial interpretation.

    Translates raw :class:`~domain.schemas.FinancialData` figures into
    qualitative assessments (Alta / Moderada / Baixa) and produces lists
    of identified strengths and risks.

    All logic is deterministic and does not rely on any AI model.
    """

    # ------------------------------------------------------------------
    # BaseAgent contract
    # ------------------------------------------------------------------

    def execute(self, data: FinancialData) -> FinancialAnalysis:
        """Analyse the provided financial data and return a structured result.

        Args:
            data: :class:`~domain.schemas.FinancialData` object containing
                company figures (may contain ``None`` fields).

        Returns:
            :class:`~domain.schemas.FinancialAnalysis` with qualitative
            ratings and lists of strengths and risks.
        """
        logger.info("AnalystAgent executing for company=%r.", data.company)

        revenue = _parse_currency(data.revenue)
        profit = _parse_currency(data.profit)
        debt = _parse_currency(data.debt)
        equity = _parse_currency(data.equity)

        liquidity = self._assess_liquidity(profit, revenue)
        profitability = self._assess_profitability(profit, revenue)
        debt_level = self._assess_debt_level(debt, equity)
        strengths = self._identify_strengths(revenue, profit, debt, equity)
        risks = self._identify_risks(revenue, profit, debt, equity)

        analysis = FinancialAnalysis(
            liquidity=liquidity,
            profitability=profitability,
            debt_level=debt_level,
            strengths=strengths,
            risks=risks,
        )

        logger.info(
            "AnalystAgent finished: liquidity=%r profitability=%r debt_level=%r.",
            liquidity,
            profitability,
            debt_level,
        )
        return analysis

    # ------------------------------------------------------------------
    # Assessment helpers (each with a single, clear responsibility)
    # ------------------------------------------------------------------

    @staticmethod
    def _assess_liquidity(profit: float, revenue: float) -> str:
        """Rate liquidity based on the profit-to-revenue ratio.

        Args:
            profit: Net profit (parsed numeric).
            revenue: Total revenue (parsed numeric).

        Returns:
            ``"Alta"``, ``"Moderada"``, or ``"Baixa"``.
        """
        if revenue <= 0:
            return "Dados insuficientes"
        ratio = profit / revenue
        if ratio >= _HIGH_LIQUIDITY_THRESHOLD:
            return "Alta"
        if ratio >= _MOD_LIQUIDITY_THRESHOLD:
            return "Moderada"
        return "Baixa"

    @staticmethod
    def _assess_profitability(profit: float, revenue: float) -> str:
        """Rate profitability based on net margin.

        Args:
            profit: Net profit (parsed numeric).
            revenue: Total revenue (parsed numeric).

        Returns:
            ``"Alta"``, ``"Moderada"``, or ``"Baixa"``.
        """
        if revenue <= 0:
            return "Dados insuficientes"
        margin = profit / revenue
        if margin >= _HIGH_MARGIN_THRESHOLD:
            return "Alta"
        if margin >= _MODERATE_MARGIN_THRESHOLD:
            return "Moderada"
        return "Baixa"

    @staticmethod
    def _assess_debt_level(debt: float, equity: float) -> str:
        """Rate debt level relative to total equity.

        Args:
            debt: Total debt (parsed numeric).
            equity: Total equity (parsed numeric).

        Returns:
            ``"Saudável"``, ``"Moderado"``, or ``"Elevado"``.
        """
        if equity <= 0:
            return "Dados insuficientes"
        ratio = debt / equity
        if ratio < 0.40:
            return "Saudável"
        if ratio < 0.80:
            return "Moderado"
        return "Elevado"

    @staticmethod
    def _identify_strengths(
        revenue: float, profit: float, debt: float, equity: float
    ) -> list[str]:
        """Compile a list of positive financial indicators.

        Args:
            revenue: Total revenue.
            profit: Net profit.
            debt: Total debt.
            equity: Total equity.

        Returns:
            List of human-readable strength statements.
        """
        strengths: list[str] = []

        if revenue > 0:
            strengths.append(f"Receita sólida de R$ {revenue:.1f} bilhões")

        if revenue > 0 and profit / revenue >= _HIGH_MARGIN_THRESHOLD:
            strengths.append("Margem líquida elevada acima de 20%")
        elif revenue > 0 and profit / revenue >= _MODERATE_MARGIN_THRESHOLD:
            strengths.append("Margem líquida saudável acima de 8%")

        if equity > 0 and debt / equity < 0.40:
            strengths.append("Baixo nível de alavancagem financeira")

        if equity > 0 and equity > debt:
            strengths.append("Patrimônio líquido superior à dívida total")

        if not strengths:
            strengths.append("Dados insuficientes para identificar pontos fortes")

        return strengths

    @staticmethod
    def _identify_risks(
        revenue: float, profit: float, debt: float, equity: float
    ) -> list[str]:
        """Compile a list of financial risk factors.

        Args:
            revenue: Total revenue.
            profit: Net profit.
            debt: Total debt.
            equity: Total equity.

        Returns:
            List of human-readable risk statements.
        """
        risks: list[str] = []

        if revenue > 0 and profit / revenue < _MODERATE_MARGIN_THRESHOLD:
            risks.append("Margem líquida abaixo de 8% — pressão sobre lucratividade")

        if equity > 0 and debt / equity >= 0.80:
            risks.append("Alto nível de alavancagem — risco de inadimplência")
        elif equity > 0 and debt / equity >= 0.40:
            risks.append("Nível de dívida moderado — monitoramento necessário")

        if profit <= 0:
            risks.append("Lucro negativo ou ausente — viabilidade comprometida")

        # Standard market risks always applicable
        risks.append("Exposição a variações cambiais e macroeconômicas")
        risks.append("Sensibilidade a mudanças regulatórias do setor")

        return risks
