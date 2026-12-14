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
        default="Tài chính Doanh nghiệp & Định giá (APA 7th, Phân tích BCTC & Tỷ số)",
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
            profile_name="Tài chính Doanh nghiệp & Định giá (APA 7th, Phân tích BCTC & Tỷ số)",
            is_builtin=True,
            created_at=now,
            updated_at=now,
            profile=ProfessorProfile(
                profile_name="Tài chính Doanh nghiệp & Định giá (APA 7th, Phân tích BCTC & Tỷ số)",
                domain_mode="economics_business",
                citation_style="APA 7th",
                tone="analytical_critical",
                enforce_academic_markdown_skill=True,
                rubric_criteria=[
                    RubricCriterion(
                        criterion="Phân tích Báo cáo Tài chính & Dòng tiền",
                        weight_percent=35,
                        must_have_evidence="Đối chiếu doanh thu, biên lợi nhuận, dòng tiền tự do (FCF), tốc độ tăng trưởng YoY/CAGR chính xác theo tọa độ BCTC và dữ liệu bảng",
                    ),
                    RubricCriterion(
                        criterion="Hệ thống Tỷ số Tài chính & Định giá (DCF/WACC/CAPM)",
                        weight_percent=30,
                        must_have_evidence="Phân rã DuPont ROE/ROA, đòn bẩy tài chính D/E, rủi ro nợ xấu NPL/thanh khoản và kiểm định nhạy cảm giả định định giá",
                    ),
                    RubricCriterion(
                        criterion="Tranh luận Rủi ro Hai chiều (Bull vs. Bear) & Bảng biểu",
                        weight_percent=20,
                        must_have_evidence="Trình bày song song động lực tăng trưởng và rủi ro bảng cân đối/thị trường cùng bảng Markdown và biểu đồ định lượng chuẩn xác",
                    ),
                    RubricCriterion(
                        criterion="Chuẩn trích dẫn APA 7th & Văn phong Tài chính Học thuật",
                        weight_percent=15,
                        must_have_evidence="100% trích dẫn hợp lệ trong references.bib và tọa độ bảng BCTC, không bịa số liệu, không có văn phong AI rập khuôn",
                    ),
                ],
            ),
        ),
        ProfessorProfilePreset(
            id="builtin-macro-policy",
            profile_name="Kinh tế Vĩ mô & Chính sách công (Harvard, Dữ liệu chuỗi thời gian & Phản biện)",
            is_builtin=True,
            created_at=now,
            updated_at=now,
            profile=ProfessorProfile(
                profile_name="Kinh tế Vĩ mô & Chính sách công (Harvard, Dữ liệu chuỗi thời gian & Phản biện)",
                domain_mode="economics_business",
                citation_style="Harvard",
                tone="formal_academic",
                enforce_academic_markdown_skill=True,
                rubric_criteria=[
                    RubricCriterion(
                        criterion="Cơ chế Truyền dẫn Vĩ mô & Khung Lý thuyết",
                        weight_percent=30,
                        must_have_evidence="Phân tích chặt chẽ cơ chế truyền dẫn chính sách tiền tệ/tài khóa, Đường Phillips, lạm phát kỳ vọng, tỷ giá và chu kỳ kinh tế",
                    ),
                    RubricCriterion(
                        criterion="Dẫn chứng Chuỗi thời gian & Số liệu Thực nghiệm",
                        weight_percent=35,
                        must_have_evidence="Trích dẫn chính xác chuỗi số liệu GDP, CPI, lãi suất, cung tiền, cán cân thương mại từ báo cáo vĩ mô (GSO/SBV/IMF/WB) và tập dữ liệu CSV/XLSX",
                    ),
                    RubricCriterion(
                        criterion="Phản biện Độ trễ Chính sách & Đánh đổi Vĩ mô",
                        weight_percent=20,
                        must_have_evidence="Đánh giá hai chiều giữa hiệu quả kích thích tăng trưởng với rủi ro lạm phát, lấn át đầu tư tư nhân, độ trễ thực thi và cú sốc bên ngoài",
                    ),
                    RubricCriterion(
                        criterion="Chuẩn trích dẫn Harvard & Bố cục Báo cáo Chính sách",
                        weight_percent=15,
                        must_have_evidence="Trích dẫn Harvard nhất quán, bảng biểu chuỗi thời gian rõ đơn vị tính và hàm ý chính sách có tính khả thi",
                    ),
                ],
            ),
        ),
        ProfessorProfilePreset(
            id="builtin-econometrics-quant",
            profile_name="Kinh tế lượng & Nghiên cứu định lượng (APA 7th, Hồi quy & Kiểm định mô hình)",
            is_builtin=True,
            created_at=now,
            updated_at=now,
            profile=ProfessorProfile(
                profile_name="Kinh tế lượng & Nghiên cứu định lượng (APA 7th, Hồi quy & Kiểm định mô hình)",
                domain_mode="economics_business",
                citation_style="APA 7th",
                tone="formal_academic",
                enforce_academic_markdown_skill=True,
                rubric_criteria=[
                    RubricCriterion(
                        criterion="Thiết kế Mô hình Kinh tế lượng & Giả thuyết Nghiên cứu",
                        weight_percent=30,
                        must_have_evidence="Đặc tả rõ biến phụ thuộc, biến độc lập, biến kiểm soát, phương trình hồi quy (OLS/FEM/REM/VAR/GMM) và cơ sở lý thuyết",
                    ),
                    RubricCriterion(
                        criterion="Kết quả Ước lượng & Kiểm định Ý nghĩa Thống kê",
                        weight_percent=35,
                        must_have_evidence="Báo cáo trung thực hệ số hồi quy, sai số chuẩn, p-value, R-squared, thống kê mô tả và ma trận tương quan chạy trực tiếp từ quant_results.json",
                    ),
                    RubricCriterion(
                        criterion="Kiểm định Khuyết tật Mô hình & Phản biện Nội sinh",
                        weight_percent=20,
                        must_have_evidence="Thảo luận rõ đa cộng tuyến (VIF), phương sai sai số thay đổi, tự tương quan, vấn đề nội sinh, thiếu biến và thiên lệch chọn mẫu",
                    ),
                    RubricCriterion(
                        criterion="Chuẩn trích dẫn APA 7th & Biểu đồ Định lượng 300 DPI",
                        weight_percent=15,
                        must_have_evidence="Bảng kết quả hồi quy chuẩn học thuật, biểu đồ phân tích định lượng rõ ràng, trích dẫn APA 7th chính xác tuyệt đối",
                    ),
                ],
            ),
        ),
        ProfessorProfilePreset(
            id="builtin-strategy-market",
            profile_name="Quản trị Chiến lược & Thị trường (APA 7th, Case Study & SWOT/PESTEL)",
            is_builtin=True,
            created_at=now,
            updated_at=now,
            profile=ProfessorProfile(
                profile_name="Quản trị Chiến lược & Thị trường (APA 7th, Case Study & SWOT/PESTEL)",
                domain_mode="economics_business",
                citation_style="APA 7th",
                tone="practical_applied",
                enforce_academic_markdown_skill=True,
                rubric_criteria=[
                    RubricCriterion(
                        criterion="Khung Phân tích Chiến lược (SWOT/PESTEL/Five Forces)",
                        weight_percent=30,
                        must_have_evidence="Vận dụng sâu sắc khung PESTEL, SWOT, Porter's Five Forces và chuỗi giá trị gắn với bối cảnh ngành thực tiễn",
                    ),
                    RubricCriterion(
                        criterion="Dẫn chứng Case Study Doanh nghiệp & Số liệu Thị trường",
                        weight_percent=35,
                        must_have_evidence="Đối chiếu thị phần, tăng trưởng doanh thu, chi phí khách hàng và bằng chứng thực tế từ báo cáo ngành/doanh nghiệp",
                    ),
                    RubricCriterion(
                        criterion="Đánh giá Đánh đổi Chiến lược (Bull vs. Bear) & Lộ trình Thực thi",
                        weight_percent=20,
                        must_have_evidence="Phản biện rõ rào cản gia nhập, rủi ro triển khai, nguồn lực tài chính và đề xuất giải pháp quản trị đo lường được",
                    ),
                    RubricCriterion(
                        criterion="Chuẩn trích dẫn APA 7th & Văn phong Phân tích Sắc sảo",
                        weight_percent=15,
                        must_have_evidence="Trích dẫn APA 7th nhất quán, bảng so sánh đối thủ chuẩn Markdown và câu văn tự nhiên không sáo rỗng",
                    ),
                ],
            ),
        ),
    ]
