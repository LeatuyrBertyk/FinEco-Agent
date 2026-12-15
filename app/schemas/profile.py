"""Professor Profile and Rubric Criterion schemas (`state/professor_profile.json`)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

DomainMode = Literal["economics_business", "stem_math", "general_academic"]


class SourcePriorityConfig(BaseModel):
    """Explicit professor source prioritization rules (Gemini-schema safe)."""

    require_local_slides_for_definitions: bool = True
    min_recent_peer_reviewed: int = Field(default=5, ge=0)
    recent_years_window: int = Field(default=5, ge=1)


class StructuralPreferencesConfig(BaseModel):
    """Explicit structural and stylistic preferences (Gemini-schema safe)."""

    require_counter_arguments: bool = True
    person_perspective: str = "third_person"
    visual_density: str = "medium"


def default_source_priority() -> SourcePriorityConfig:
    """Default professor source prioritization rules."""
    return SourcePriorityConfig(
        require_local_slides_for_definitions=True,
        min_recent_peer_reviewed=5,
        recent_years_window=5,
    )


def default_structural_preferences() -> StructuralPreferencesConfig:
    """Default structural and stylistic preferences."""
    return StructuralPreferencesConfig(
        require_counter_arguments=True,
        person_perspective="third_person",
        visual_density="medium",
    )


def default_banned_phrases() -> list[str]:
    """Default AI cliché blocklist covering both English and Vietnamese essays."""
    return [
        "delve into",
        "in today's fast-paced world",
        "in conclusion, it is clear",
        "a testament to",
        "rich tapestry",
        "game-changer",
        "revolutionize the landscape",
        "trong thế giới hiện đại ngày nay",
        "không thể phủ nhận rằng",
        "như một minh chứng rõ nét",
        "tóm lại, có thể thấy rõ ràng",
        "đóng vai trò vô cùng quan trọng",
        "không chỉ dừng lại ở",
        "điều này cho thấy tầm quan trọng của",
        "đây chính là yếu tố then chốt",
        "hãy cùng đi sâu vào",
        "bức tranh toàn cảnh",
        "bước ngoặt mang tính lịch sử",
        "minh chứng sống động",
        "đóng vai trò then chốt",
    ]


class RubricCriterion(BaseModel):
    """Single grading rubric criterion used by Planning, Outlining, and Critic agents."""

    criterion: str = Field(min_length=1)
    weight_percent: int = Field(ge=0, le=100)
    must_have_evidence: str = Field(min_length=1)


def default_rubric_criteria() -> list[RubricCriterion]:
    """Balanced Finance & Economics academic essay rubric template summing to 100%."""
    return [
        RubricCriterion(
            criterion="Conceptual Accuracy & Slide Grounding",
            weight_percent=30,
            must_have_evidence="Accurate finance, economics, and management frameworks anchored to course slides, financial reports, or textbooks",
        ),
        RubricCriterion(
            criterion="Critical Analysis & Evidence Depth",
            weight_percent=35,
            must_have_evidence="Verified empirical statistics, financial ratios, econometric results, and balanced Bull vs. Bear counter-arguments",
        ),
        RubricCriterion(
            criterion="Structure, Coherence & Visual Support",
            weight_percent=20,
            must_have_evidence="Clear thesis progression with integrated Markdown tables and quantitative charts",
        ),
        RubricCriterion(
            criterion="Citation Integrity & Academic Tone",
            weight_percent=15,
            must_have_evidence="Verified bibliography entries formatted consistently with zero AI clichés and zero fabricated numbers",
        ),
    ]


class ProfessorProfile(BaseModel):
    """Customizable professor persona and grading contract (`state/professor_profile.json`)."""

    profile_name: str = Field(
        default="Corporate Finance & Valuation (APA 7th, Financial Statements & Ratios)",
        min_length=1,
    )
    domain_mode: DomainMode = Field(
        default="economics_business",
        description=(
            "Disciplinary authoring mode controlling skill ruleset and validator checks: "
            "'economics_business' (Finance, Banking, Economics & Business Administration - default), "
            "'general_academic', or legacy 'stem_math'."
        ),
    )
    citation_style: Literal["APA 7th", "IEEE", "Chicago", "Harvard"] = "APA 7th"
    tone: Literal["formal_academic", "analytical_critical", "practical_applied"] = (
        "analytical_critical"
    )
    enforce_academic_markdown_skill: bool = Field(
        default=True,
        description=(
            "Inject FinEcon authoring skill (`templates/economics_skill.md`) into Outliner/Writer/Critic prompts, "
            "deterministic sanitizers, and blocking validators."
        ),
    )
    voice_sample: str = Field(
        default="",
        description=(
            "Optional 2-3 paragraphs written by the user so the Writer and Humanizer "
            "mirror their natural sentence cadence and academic voice."
        ),
    )
    source_priority: SourcePriorityConfig = Field(
        default_factory=default_source_priority
    )
    structural_preferences: StructuralPreferencesConfig = Field(
        default_factory=default_structural_preferences
    )
    banned_phrases: list[str] = Field(default_factory=default_banned_phrases)
    rubric_criteria: list[RubricCriterion] = Field(
        default_factory=default_rubric_criteria
    )

    @field_validator("voice_sample", mode="before")
    @classmethod
    def _default_missing_voice_sample(cls, value: Any) -> str:
        """Fallback to empty string when legacy project profiles store null/missing voice_sample."""
        if value is None:
            return ""
        return str(value)

    @field_validator("enforce_academic_markdown_skill", mode="before")
    @classmethod
    def _default_missing_academic_skill(cls, value: Any) -> Any:
        """Fallback to True when legacy project profiles store null/missing value."""
        if value is None:
            return True
        return value

    @field_validator("domain_mode", mode="before")
    @classmethod
    def _default_missing_domain_mode(cls, value: Any) -> Any:
        """Fallback to 'economics_business' when legacy profiles omit or store null domain_mode."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return "economics_business"
        return value

    @field_validator("source_priority", mode="before")
    @classmethod
    def _default_missing_source_priority(cls, value: Any) -> Any:
        """Fallback to default SourcePriorityConfig when missing/null."""
        if value is None:
            return default_source_priority()
        return value

    @field_validator("structural_preferences", mode="before")
    @classmethod
    def _default_missing_structural_preferences(cls, value: Any) -> Any:
        """Fallback to default StructuralPreferencesConfig when missing/null."""
        if value is None:
            return default_structural_preferences()
        return value


class ProfessorProfilePreset(BaseModel):
    """Reusable professor profile preset persisted in SQLite or provided as a built-in template."""

    id: str
    profile_name: str
    profile: ProfessorProfile
    is_builtin: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


def default_builtin_profile_presets() -> list[ProfessorProfilePreset]:
    """Return the 4 built-in Finance, Banking, Economics & Business Administration presets."""
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    return [
        ProfessorProfilePreset(
            id="builtin-corporate-finance",
            profile_name="Corporate Finance & Valuation (APA 7th, Financial Statements & Ratios)",
            is_builtin=True,
            created_at=now,
            updated_at=now,
            profile=ProfessorProfile(
                profile_name="Corporate Finance & Valuation (APA 7th, Financial Statements & Ratios)",
                domain_mode="economics_business",
                citation_style="APA 7th",
                tone="analytical_critical",
                enforce_academic_markdown_skill=True,
                rubric_criteria=[
                    RubricCriterion(
                        criterion="Financial Statement & Cash Flow Analysis",
                        weight_percent=35,
                        must_have_evidence="Verify revenue, profit margins, free cash flow (FCF), and YoY/CAGR growth accurately against financial statement tables",
                    ),
                    RubricCriterion(
                        criterion="Financial Ratios & Valuation (DCF/WACC/CAPM)",
                        weight_percent=30,
                        must_have_evidence="Include DuPont ROE/ROA decomposition, D/E leverage, NPL/liquidity risks, and valuation sensitivity checks",
                    ),
                    RubricCriterion(
                        criterion="Bull vs. Bear Risk Debate & Visual Evidence",
                        weight_percent=20,
                        must_have_evidence="Balance growth drivers against balance-sheet and market risks with clean Markdown tables and quantitative charts",
                    ),
                    RubricCriterion(
                        criterion="APA 7th Citation Integrity & Academic Financial Tone",
                        weight_percent=15,
                        must_have_evidence="100% verified citations in references.bib and table coordinates, zero fabricated numbers, and zero AI clichés",
                    ),
                ],
            ),
        ),
        ProfessorProfilePreset(
            id="builtin-macro-policy",
            profile_name="Macroeconomics & Public Policy (Harvard, Time-Series & Policy Analysis)",
            is_builtin=True,
            created_at=now,
            updated_at=now,
            profile=ProfessorProfile(
                profile_name="Macroeconomics & Public Policy (Harvard, Time-Series & Policy Analysis)",
                domain_mode="economics_business",
                citation_style="Harvard",
                tone="formal_academic",
                enforce_academic_markdown_skill=True,
                rubric_criteria=[
                    RubricCriterion(
                        criterion="Macroeconomic Transmission & Theoretical Framework",
                        weight_percent=30,
                        must_have_evidence="Analyze monetary/fiscal transmission mechanisms, the Phillips Curve, inflation expectations, exchange rates, and business cycles",
                    ),
                    RubricCriterion(
                        criterion="Time-Series Evidence & Empirical Statistics",
                        weight_percent=35,
                        must_have_evidence="Cite verified GDP, CPI, interest rate, money supply, and trade balance series from official reports (GSO/SBV/IMF/WB) and CSV/XLSX datasets",
                    ),
                    RubricCriterion(
                        criterion="Policy Lags & Macroeconomic Trade-Offs",
                        weight_percent=20,
                        must_have_evidence="Evaluate stimulus benefits against inflation risk, crowding-out effects, implementation lags, and external shocks",
                    ),
                    RubricCriterion(
                        criterion="Harvard Citation Style & Policy Report Structure",
                        weight_percent=15,
                        must_have_evidence="Consistent Harvard citations, clearly labeled time-series tables with units, and actionable policy implications",
                    ),
                ],
            ),
        ),
        ProfessorProfilePreset(
            id="builtin-econometrics-quant",
            profile_name="Econometrics & Quantitative Research (APA 7th, Regression & Diagnostics)",
            is_builtin=True,
            created_at=now,
            updated_at=now,
            profile=ProfessorProfile(
                profile_name="Econometrics & Quantitative Research (APA 7th, Regression & Diagnostics)",
                domain_mode="economics_business",
                citation_style="APA 7th",
                tone="formal_academic",
                enforce_academic_markdown_skill=True,
                rubric_criteria=[
                    RubricCriterion(
                        criterion="Econometric Specification & Research Hypotheses",
                        weight_percent=30,
                        must_have_evidence="Specify dependent, independent, and control variables, model equations (OLS/FEM/REM/VAR/GMM), and theoretical grounding",
                    ),
                    RubricCriterion(
                        criterion="Estimation Results & Statistical Significance",
                        weight_percent=35,
                        must_have_evidence="Report coefficients, standard errors, p-values, R-squared, descriptive statistics, and correlation matrices directly from quant_results.json",
                    ),
                    RubricCriterion(
                        criterion="Model Diagnostics & Endogeneity Critique",
                        weight_percent=20,
                        must_have_evidence="Discuss multicollinearity (VIF), heteroskedasticity, autocorrelation, endogeneity, omitted variables, and sample selection bias",
                    ),
                    RubricCriterion(
                        criterion="APA 7th Citations & 300 DPI Quantitative Figures",
                        weight_percent=15,
                        must_have_evidence="Publication-grade regression tables, clear quantitative charts, and strictly verified APA 7th citations",
                    ),
                ],
            ),
        ),
        ProfessorProfilePreset(
            id="builtin-strategy-market",
            profile_name="Strategic Management & Market Analysis (APA 7th, Case Study & SWOT/PESTEL)",
            is_builtin=True,
            created_at=now,
            updated_at=now,
            profile=ProfessorProfile(
                profile_name="Strategic Management & Market Analysis (APA 7th, Case Study & SWOT/PESTEL)",
                domain_mode="economics_business",
                citation_style="APA 7th",
                tone="practical_applied",
                enforce_academic_markdown_skill=True,
                rubric_criteria=[
                    RubricCriterion(
                        criterion="Strategic Frameworks (SWOT/PESTEL/Five Forces)",
                        weight_percent=30,
                        must_have_evidence="Apply PESTEL, SWOT, Porter's Five Forces, and value-chain analysis grounded in the concrete industry context",
                    ),
                    RubricCriterion(
                        criterion="Corporate Case Studies & Market Metrics",
                        weight_percent=35,
                        must_have_evidence="Benchmark market share, revenue growth, customer acquisition cost, and empirical findings from industry and company reports",
                    ),
                    RubricCriterion(
                        criterion="Strategic Trade-Offs (Bull vs. Bear) & Execution Roadmap",
                        weight_percent=20,
                        must_have_evidence="Critique entry barriers, execution risks, capital constraints, and measurable management recommendations",
                    ),
                    RubricCriterion(
                        criterion="APA 7th Citations & Sharp Analytical Prose",
                        weight_percent=15,
                        must_have_evidence="Consistent APA 7th citations, clean Markdown competitor comparison tables, and natural cliché-free academic prose",
                    ),
                ],
            ),
        ),
    ]
