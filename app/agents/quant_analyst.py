"""Stage 2 Quantitative & Econometrics Analysis Agent (`code-interpreter` pattern).

Inspects uploaded `.csv` / `.xlsx` datasets, uses `MODEL_DATA_CODE` (Gemini) to synthesize
a sandboxed Python analysis script (`pandas`, `numpy`, `statsmodels`, `scipy`, `matplotlib`),
executes it in a 30s subprocess with 1x auto-repair on exception, registers 300-DPI charts
in `assets/generated/`, and persists verified numbers to `state/quant_results.json`.
"""

from __future__ import annotations

import ast
import json
import logging
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from app.config import WorkspacePaths, build_python_script_cmd, slugify
from app.schemas.project import AssetItem, Project
from app.services.llm_client import LLMClientProtocol, call_llm_structured
from app.services.visual_agent import load_asset_catalog, save_asset_catalog

logger = logging.getLogger(__name__)

QUANT_SUBPROCESS_TIMEOUT_SECONDS = 30
QUANT_CHART_DPI = 300
QUANT_MAX_REPAIR_ATTEMPTS = 1

ALLOWED_QUANT_IMPORTS: frozenset[str] = frozenset(
    {
        "pandas",
        "numpy",
        "statsmodels",
        "scipy",
        "matplotlib",
        "json",
        "math",
        "statistics",
        "pathlib",
        "re",
        "warnings",
        "collections",
        "datetime",
    }
)

FORBIDDEN_QUANT_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
    }
)

FORBIDDEN_QUANT_ATTRIBUTES: frozenset[str] = frozenset(
    {
        "system",
        "popen",
        "spawn",
        "fork",
        "kill",
        "unlink",
        "rmdir",
        "rmtree",
        "remove",
        "__subclasses__",
        "__builtins__",
        "__globals__",
        "__import__",
    }
)

QUANT_SYSTEM_INSTRUCTION = (
    "You are an expert Quantitative Economist & Financial Data Scientist writing clean, "
    "bug-free Python econometric and financial analysis scripts. "
    "Use ONLY `pandas`, `numpy`, `statsmodels`, `scipy`, `matplotlib.pyplot`, `json`, `math`, `statistics`, `pathlib`. "
    "NEVER fabricate data — compute every statistic strictly from the provided CSV/XLSX files. "
    "Save 2-3 crisp publication-grade economic charts at 300 DPI (`dpi=OUTPUT_DPI`) inside `CHARTS_DIR` "
    "and write all verified numeric metrics, ratios, correlations, and regression results to `RESULTS_JSON_PATH` as UTF-8 JSON. "
    "Return strictly valid JSON matching the QuantScriptPayload schema."
)


class QuantScriptPayload(BaseModel):
    """Structured output returned by `MODEL_DATA_CODE` containing Python analysis code."""

    analysis_plan: str = Field(
        default="",
        description="Brief summary of financial ratios, growth metrics, statistical tests, and charts to compute.",
    )
    script_code: str = Field(min_length=1)


class QuantChartArtifact(BaseModel):
    """Metadata for a 300-DPI quantitative PNG chart saved under `assets/generated/`."""

    filename: str
    relative_path: str
    title: str = ""
    description: str = ""
    width: int = 0
    height: int = 0


class QuantDatasetProfile(BaseModel):
    """Schema and 5-row sample preview extracted from an uploaded CSV/XLSX dataset."""

    filename: str
    file_path: str
    sheet_name: str = ""
    row_count: int = 0
    columns: list[str] = Field(default_factory=list)
    dtypes: dict[str, str] = Field(default_factory=dict)
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)


class QuantAnalysisResult(BaseModel):
    """Verified quantitative computation results persisted to `state/quant_results.json`."""

    project_id: str
    datasets: list[QuantDatasetProfile] = Field(default_factory=list)
    analysis_plan: str = ""
    metrics: dict[str, Any] = Field(default_factory=dict)
    descriptive_stats: dict[str, Any] = Field(default_factory=dict)
    growth_and_ratios: dict[str, Any] = Field(default_factory=dict)
    correlations: dict[str, Any] = Field(default_factory=dict)
    regressions: list[dict[str, Any]] = Field(default_factory=list)
    key_findings: list[str] = Field(default_factory=list)
    charts: list[QuantChartArtifact] = Field(default_factory=list)
    script_executed: bool = False
    repair_attempted: bool = False
    used_deterministic_fallback: bool = False
    warnings: list[str] = Field(default_factory=list)


def discover_tabular_files(workspace: WorkspacePaths) -> list[Path]:
    """Return sorted `.csv` and `.xlsx` input files inside `workspace.inputs`."""
    if not workspace.inputs.is_dir():
        return []
    return sorted(
        p
        for p in workspace.inputs.iterdir()
        if p.is_file() and p.suffix.lower() in {".csv", ".xlsx"}
    )


def _json_safe_value(val: Any) -> Any:
    """Convert numpy/pandas scalars and NaNs into clean JSON-serializable Python values."""
    if val is None:
        return None
    if isinstance(val, (str, bool, int)):
        return val
    if isinstance(val, float):
        if pd.isna(val) or val != val:
            return None
        return round(float(val), 6)
    if hasattr(val, "item"):
        try:
            return _json_safe_value(val.item())
        except Exception:
            pass
    if pd.isna(val):
        return None
    return str(val)


def inspect_tabular_datasets(files: Sequence[Path]) -> list[QuantDatasetProfile]:
    """Read column schemas, dtypes, row counts, and 5 sample rows for each CSV/XLSX file."""
    profiles: list[QuantDatasetProfile] = []
    for file_path in files:
        ext = file_path.suffix.lower()
        try:
            if ext == ".csv":
                df = pd.read_csv(file_path)
                sheets: list[tuple[str, pd.DataFrame]] = [("", df)]
            elif ext == ".xlsx":
                sheet_map = pd.read_excel(file_path, sheet_name=None)
                sheets = [(str(k), v) for k, v in sheet_map.items()]
            else:
                continue
        except Exception as exc:
            logger.warning("Failed inspecting tabular file %s: %s", file_path.name, exc)
            continue

        for sheet_name, df in sheets:
            if df is None or df.empty:
                continue
            df = df.dropna(how="all").dropna(axis=1, how="all")
            if df.empty:
                continue
            cols = [str(c) for c in df.columns]
            dtypes = {str(col): str(df[col].dtype) for col in df.columns}
            sample_records: list[dict[str, Any]] = []
            for row in df.head(5).to_dict(orient="records"):
                sample_records.append(
                    {str(k): _json_safe_value(v) for k, v in row.items()}
                )
            profiles.append(
                QuantDatasetProfile(
                    filename=file_path.name,
                    file_path=str(file_path.resolve()),
                    sheet_name=sheet_name,
                    row_count=int(len(df)),
                    columns=cols,
                    dtypes=dtypes,
                    sample_rows=sample_records,
                )
            )
    return profiles


def validate_quant_script(script_code: str) -> list[str]:
    """Statically validate generated quantitative Python script via AST allowlist."""
    errors: list[str] = []
    if not script_code or not script_code.strip():
        return ["Quant script is empty."]

    try:
        tree = ast.parse(script_code)
    except SyntaxError as exc:
        return [f"SyntaxError in generated quant script: {exc}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in ALLOWED_QUANT_IMPORTS:
                    errors.append(f"Disallowed import in quant script: '{alias.name}'")
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append("Relative imports are disallowed in quant script.")
            elif node.module:
                root_pkg = node.module.split(".")[0]
                if root_pkg not in ALLOWED_QUANT_IMPORTS:
                    errors.append(
                        f"Disallowed from-import in quant script: '{node.module}'"
                    )
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id in FORBIDDEN_QUANT_CALLS
            ):
                errors.append(f"Disallowed builtin call: '{node.func.id}()'")
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr in FORBIDDEN_QUANT_ATTRIBUTES:
                    errors.append(f"Disallowed attribute call: '.{node.func.attr}()'")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_QUANT_ATTRIBUTES:
                errors.append(f"Disallowed attribute access: '.{node.attr}'")

    return errors


def _build_subprocess_wrapper(
    *,
    script_code: str,
    input_dir: Path,
    data_files: dict[str, str],
    charts_dir: Path,
    results_json_path: Path,
) -> str:
    """Wrap validated quant script with non-interactive Matplotlib backend and explicit path constants."""
    preamble = (
        "import json\n"
        "from pathlib import Path\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        f"INPUT_DIR = Path({str(input_dir.resolve())!r})\n"
        f"DATA_FILES = {json.dumps(data_files, ensure_ascii=False)}\n"
        f"CHARTS_DIR = Path({str(charts_dir.resolve())!r})\n"
        "CHARTS_DIR.mkdir(parents=True, exist_ok=True)\n"
        f"RESULTS_JSON_PATH = Path({str(results_json_path.resolve())!r})\n"
        f"OUTPUT_DPI = {QUANT_CHART_DPI}\n\n"
    )
    return preamble + script_code.strip() + "\n"


def execute_quant_script_subprocess(
    *,
    script_code: str,
    workspace: WorkspacePaths,
    data_files: dict[str, str],
    results_json_path: Path,
    timeout_seconds: int = QUANT_SUBPROCESS_TIMEOUT_SECONDS,
) -> tuple[bool, str]:
    """Execute a validated Python quant script in an isolated subprocess with strict timeout."""
    safety_errors = validate_quant_script(script_code)
    if safety_errors:
        return False, "AST safety check failed: " + "; ".join(safety_errors)

    workspace.assets_generated.mkdir(parents=True, exist_ok=True)
    results_json_path.parent.mkdir(parents=True, exist_ok=True)
    if results_json_path.exists():
        results_json_path.unlink()

    wrapped_code = _build_subprocess_wrapper(
        script_code=script_code,
        input_dir=workspace.inputs,
        data_files=data_files,
        charts_dir=workspace.assets_generated,
        results_json_path=results_json_path,
    )

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix="_quant_analysis.py",
        encoding="utf-8",
        delete=False,
    ) as tmp_file:
        tmp_file.write(wrapped_code)
        tmp_path = Path(tmp_file.name)

    try:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "MPLBACKEND": "Agg",
            "PYTHONIOENCODING": "utf-8",
        }
        for key in (
            "HOME",
            "TMPDIR",
            "TEMP",
            "TMP",
            "VIRTUAL_ENV",
            "LD_LIBRARY_PATH",
            "SYSTEMROOT",
            "COMSPEC",
            "LOCALAPPDATA",
            "USERPROFILE",
        ):
            if key in os.environ:
                env[key] = os.environ[key]

        completed = subprocess.run(
            build_python_script_cmd(tmp_path),
            cwd=str(workspace.root),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env,
            check=False,
        )
        if completed.returncode != 0:
            err_msg = (completed.stderr or completed.stdout or "").strip()
            return (
                False,
                f"Subprocess exited with code {completed.returncode}: {err_msg[:1200]}",
            )
        if not results_json_path.is_file():
            return (
                False,
                "Quant script completed with exit code 0 but did not write RESULTS_JSON_PATH.",
            )
        raw = results_json_path.read_text(encoding="utf-8").strip()
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return False, "RESULTS_JSON_PATH must contain a top-level JSON object."
        return True, ""
    except subprocess.TimeoutExpired:
        return (
            False,
            f"Quant script exceeded timeout of {timeout_seconds}s and was terminated.",
        )
    except Exception as exc:
        return False, f"Quant subprocess error: {exc}"
    finally:
        tmp_path.unlink(missing_ok=True)


def _run_deterministic_fallback_quant(
    *,
    files: Sequence[Path],
    workspace: WorkspacePaths,
    project: Project,
) -> tuple[dict[str, Any], list[Path]]:
    """Pure-Python fallback using pandas/statsmodels/scipy/matplotlib if LLM script fails twice."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import statsmodels.api as sm

    descriptive: dict[str, Any] = {}
    growth_and_ratios: dict[str, Any] = {}
    correlations: dict[str, Any] = {}
    regressions: list[dict[str, Any]] = []
    findings: list[str] = []
    chart_paths: list[Path] = []

    workspace.assets_generated.mkdir(parents=True, exist_ok=True)

    for f_idx, file_path in enumerate(files, start=1):
        try:
            df = (
                pd.read_csv(file_path)
                if file_path.suffix.lower() == ".csv"
                else pd.read_excel(file_path)
            )
        except Exception:
            continue
        df = df.dropna(how="all").dropna(axis=1, how="all")
        if df.empty:
            continue

        num_df = df.select_dtypes(include=[np.number]).dropna(how="all")
        num_cols = list(num_df.columns)
        if not num_cols:
            continue

        file_desc: dict[str, Any] = {}
        file_growth: dict[str, Any] = {}
        for col in num_cols:
            series = num_df[col].dropna()
            if series.empty:
                continue
            file_desc[str(col)] = {
                "count": int(series.count()),
                "mean": round(float(series.mean()), 4),
                "std": round(float(series.std(ddof=1)), 4) if len(series) > 1 else 0.0,
                "min": round(float(series.min()), 4),
                "median": round(float(series.median()), 4),
                "max": round(float(series.max()), 4),
            }
            if len(series) >= 2:
                first_v = float(series.iloc[0])
                last_v = float(series.iloc[-1])
                if first_v > 0 and last_v > 0:
                    periods = len(series) - 1
                    cagr = ((last_v / first_v) ** (1.0 / periods) - 1.0) * 100.0
                    file_growth[f"{col}_cagr_pct"] = round(cagr, 4)
                if first_v != 0:
                    total_chg = ((last_v - first_v) / abs(first_v)) * 100.0
                    file_growth[f"{col}_total_change_pct"] = round(total_chg, 4)

        descriptive[file_path.name] = file_desc
        if file_growth:
            growth_and_ratios[file_path.name] = file_growth

        if len(num_cols) >= 2 and len(num_df.dropna()) >= 3:
            clean_num = num_df.dropna()
            corr_matrix = clean_num.corr().round(4)
            correlations[file_path.name] = {
                str(r): {
                    str(c): float(corr_matrix.loc[r, c]) for c in corr_matrix.columns
                }
                for r in corr_matrix.index
            }

            # Run a clean OLS regression on the last numeric column vs preceding numeric columns (up to 3 predictors)
            y_col = num_cols[-1]
            x_cols = [
                c
                for c in num_cols[:-1]
                if "year" not in str(c).lower() and "nam" not in str(c).lower()
            ][:3]
            if not x_cols:
                x_cols = [num_cols[0]]
            try:
                X = sm.add_constant(clean_num[x_cols])
                y = clean_num[y_col]
                model = sm.OLS(y, X).fit()
                reg_entry = {
                    "dataset": file_path.name,
                    "dependent_var": str(y_col),
                    "independent_vars": [str(c) for c in x_cols],
                    "n_obs": int(model.nobs),
                    "r_squared": round(float(model.rsquared), 4),
                    "adj_r_squared": round(float(model.rsquared_adj), 4),
                    "f_pvalue": round(float(model.f_pvalue), 6)
                    if pd.notna(model.f_pvalue)
                    else None,
                    "coefficients": {
                        str(k): {
                            "coef": round(float(model.params[k]), 4),
                            "std_err": round(float(model.bse[k]), 4),
                            "p_value": round(float(model.pvalues[k]), 6),
                        }
                        for k in model.params.index
                    },
                }
                regressions.append(reg_entry)
                findings.append(
                    f"OLS ({file_path.name}): {y_col} ~ {' + '.join(str(c) for c in x_cols)} "
                    f"đạt R² = {reg_entry['r_squared']:.4f} (n = {reg_entry['n_obs']})."
                )
            except Exception as exc:
                logger.debug("Fallback OLS skipped for %s: %s", file_path.name, exc)

        # Generate a crisp 300-DPI economic trend / bar chart
        try:
            fig, ax = plt.subplots(figsize=(8.0, 4.5))
            x_axis = (
                df.iloc[:, 0].astype(str).tolist()
                if len(df.columns) > len(num_cols)
                else [str(i + 1) for i in range(len(num_df))]
            )
            plot_cols = [c for c in num_cols if "year" not in str(c).lower()][
                :3
            ] or num_cols[:2]
            for col in plot_cols:
                ax.plot(
                    x_axis,
                    num_df[col].values,
                    marker="o",
                    linewidth=2.0,
                    label=str(col),
                )
            ax.set_title(
                f"Quantitative Trend Analysis: {file_path.stem}",
                fontsize=11,
                fontweight="bold",
            )
            ax.set_xlabel(str(df.columns[0]))
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(frameon=False, fontsize=9)
            fig.tight_layout()
            chart_name = (
                f"quant_{f_idx:02d}_{slugify(file_path.stem, max_length=32)}.png"
            )
            chart_out = workspace.assets_generated / chart_name
            fig.savefig(chart_out, dpi=QUANT_CHART_DPI, bbox_inches="tight")
            plt.close(fig)
            chart_paths.append(chart_out)
        except Exception as exc:
            logger.warning(
                "Fallback chart generation failed for %s: %s", file_path.name, exc
            )

    payload = {
        "metrics": {
            "datasets_analyzed": len(descriptive),
            "regressions_estimated": len(regressions),
        },
        "descriptive_stats": descriptive,
        "growth_and_ratios": growth_and_ratios,
        "correlations": correlations,
        "regressions": regressions,
        "key_findings": findings,
    }
    return payload, chart_paths


def save_quant_results(workspace: WorkspacePaths, result: QuantAnalysisResult) -> Path:
    """Persist `QuantAnalysisResult` to `state/quant_results.json`."""
    workspace.state.mkdir(parents=True, exist_ok=True)
    workspace.quant_results_json.write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return workspace.quant_results_json


def load_quant_results(workspace: WorkspacePaths) -> QuantAnalysisResult | None:
    """Load `state/quant_results.json` if present, else return None."""
    if not workspace.quant_results_json.is_file():
        return None
    raw = workspace.quant_results_json.read_text(encoding="utf-8").strip()
    if not raw:
        return None
    try:
        return QuantAnalysisResult.model_validate_json(raw)
    except Exception as exc:
        logger.warning("Failed parsing %s: %s", workspace.quant_results_json, exc)
        return None


def format_quant_results_for_prompt(
    quant_results: QuantAnalysisResult | dict[str, Any] | None,
    *,
    max_chars: int = 5000,
) -> str:
    """Render verified `state/quant_results.json` numbers as a grounded context block for prompts."""
    if quant_results is None:
        return "(None — no quantitative Python script results available)"
    data = (
        quant_results.model_dump(mode="json")
        if isinstance(quant_results, QuantAnalysisResult)
        else dict(quant_results)
    )
    compact = {
        "analysis_plan": data.get("analysis_plan", ""),
        "metrics": data.get("metrics", {}),
        "descriptive_stats": data.get("descriptive_stats", {}),
        "growth_and_ratios": data.get("growth_and_ratios", {}),
        "correlations": data.get("correlations", {}),
        "regressions": data.get("regressions", []),
        "key_findings": data.get("key_findings", []),
        "charts": [
            {
                "path": c.get("relative_path", ""),
                "title": c.get("title", ""),
            }
            for c in (data.get("charts") or [])
        ],
    }
    serialized = json.dumps(compact, indent=2, ensure_ascii=False)
    if len(serialized) > max_chars:
        serialized = serialized[:max_chars] + "\n... [truncated]"
    return serialized


class QuantAnalystAgent:
    """Stage 2 Quantitative & Econometrics Agent (`MODEL_DATA_CODE` + safe Python subprocess)."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        *,
        timeout_seconds: int = QUANT_SUBPROCESS_TIMEOUT_SECONDS,
        temperature: float = 0.1,
    ) -> None:
        self.llm = llm
        self.timeout_seconds = max(5, int(timeout_seconds))
        self.temperature = temperature

    def build_script_prompt(
        self,
        *,
        project: Project,
        dataset_profiles: Sequence[QuantDatasetProfile],
        previous_script: str | None = None,
        error_traceback: str | None = None,
    ) -> str:
        """Build the `MODEL_DATA_CODE` prompt to synthesize (or auto-repair) a quantitative Python script."""
        schema_json = json.dumps(
            [p.model_dump(mode="json") for p in dataset_profiles],
            indent=2,
            ensure_ascii=False,
        )
        parts = [
            "# Quantitative & Econometric Analysis Task",
            f"- Essay Title: {project.title}",
            f"- Research Topic: {project.topic}",
            f"- Language for chart titles/findings: {project.language}",
            "",
            "# Uploaded Dataset Schemas & 5 Sample Rows",
            schema_json,
            "",
            "# Pre-defined Runtime Variables (DO NOT redefine these)",
            "- `INPUT_DIR`: pathlib.Path pointing to the project's input directory",
            "- `DATA_FILES`: dict mapping filename -> absolute file path string (e.g., `pd.read_csv(DATA_FILES['macro.csv'])`)",
            "- `CHARTS_DIR`: pathlib.Path pointing to `assets/generated/` where PNG charts MUST be saved",
            "- `RESULTS_JSON_PATH`: pathlib.Path where you MUST write the final JSON dictionary using `RESULTS_JSON_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')`",
            f"- `OUTPUT_DPI`: integer `{QUANT_CHART_DPI}` (use `dpi=OUTPUT_DPI` when calling `plt.savefig(...)`)",
            "",
            "# Computation & Charting Requirements",
            "1. Use ONLY allowed libraries: `pandas`, `numpy`, `statsmodels`, `scipy`, `matplotlib.pyplot`, `json`, `math`, `statistics`, `pathlib`.",
            "2. NEVER import `os`, `sys`, `subprocess`, `shutil`, `requests`, or call `eval`/`exec`.",
            "3. Compute topic-relevant quantitative metrics strictly from the real dataset:",
            "   - `descriptive_stats`: count, mean, std, min, median, max for key numeric columns.",
            "   - `growth_and_ratios`: YoY / CAGR growth rates and financial ratios (ROE, ROA, NPL, margin, D/E, etc.) if applicable.",
            "   - `correlations`: Pearson correlation matrix for numeric variables (rounded to 4 decimals).",
            "   - `regressions`: OLS regression via `statsmodels.api.OLS` (or `scipy.stats.linregress`) including dependent_var, independent_vars, n_obs, r_squared, adj_r_squared, coefficients with coef/std_err/p_value.",
            "   - `key_findings`: list of concise factual statements quoting the EXACT computed numbers.",
            "4. Generate 2-3 clean, publication-grade economic charts saved as `.png` files in `CHARTS_DIR` at `dpi=OUTPUT_DPI` (`plt.close('all')` after saving), and record chart metadata in `results['charts']` (list of `{filename, title, description}`).",
            "5. Convert all numpy/pandas numeric scalars to native Python `float`/`int` before calling `json.dumps`.",
            "6. Write a single JSON dict to `RESULTS_JSON_PATH` with keys: `metrics`, `descriptive_stats`, `growth_and_ratios`, `correlations`, `regressions`, `key_findings`, `charts`.",
        ]

        if previous_script and error_traceback:
            parts.extend(
                [
                    "",
                    "# AUTO-REPAIR REQUIRED (Previous Execution Failed)",
                    "Fix the exact error below and return a corrected, complete script in `QuantScriptPayload`:",
                    f"## Error / Traceback:\n{error_traceback}",
                    f"## Previous Script:\n```python\n{previous_script}\n```",
                ]
            )

        return "\n".join(parts)

    async def analyze(
        self,
        *,
        project: Project,
        workspace: WorkspacePaths,
    ) -> QuantAnalysisResult | None:
        """Run Stage 2 quantitative analysis if the project has `.csv` or `.xlsx` files."""
        files = discover_tabular_files(workspace)
        if not files:
            return None

        dataset_profiles = inspect_tabular_datasets(files)
        if not dataset_profiles:
            return None

        data_files = {p.name: str(p.resolve()) for p in files}
        workspace.assets_generated.mkdir(parents=True, exist_ok=True)
        existing_pngs = {p.name for p in workspace.assets_generated.glob("*.png")}
        raw_output_path = workspace.state / "_quant_raw_output.json"

        warnings_list: list[str] = []
        analysis_plan = ""
        script_code = ""
        repair_attempted = False
        used_fallback = False
        script_executed = False
        raw_payload: dict[str, Any] = {}

        # Attempt 1: Generate script via MODEL_DATA_CODE (Gemini) and execute in sandbox
        try:
            prompt = self.build_script_prompt(
                project=project,
                dataset_profiles=dataset_profiles,
            )
            script_resp = await call_llm_structured(
                self.llm,
                contents=prompt,
                response_schema=QuantScriptPayload,
                tier="data_code",
                task_role="data_code",
                system_instruction=QUANT_SYSTEM_INSTRUCTION,
                temperature=self.temperature,
            )
            analysis_plan = script_resp.analysis_plan.strip()
            script_code = script_resp.script_code.strip()

            ok, err_msg = execute_quant_script_subprocess(
                script_code=script_code,
                workspace=workspace,
                data_files=data_files,
                results_json_path=raw_output_path,
                timeout_seconds=self.timeout_seconds,
            )
            if not ok and QUANT_MAX_REPAIR_ATTEMPTS >= 1:
                repair_attempted = True
                warnings_list.append(
                    f"Quant script attempt 1 failed ({err_msg}); running 1x auto-repair."
                )
                repair_prompt = self.build_script_prompt(
                    project=project,
                    dataset_profiles=dataset_profiles,
                    previous_script=script_code,
                    error_traceback=err_msg,
                )
                repaired_resp = await call_llm_structured(
                    self.llm,
                    contents=repair_prompt,
                    response_schema=QuantScriptPayload,
                    tier="data_code",
                    task_role="data_code",
                    system_instruction=QUANT_SYSTEM_INSTRUCTION,
                    temperature=0.0,
                )
                if repaired_resp.analysis_plan.strip():
                    analysis_plan = repaired_resp.analysis_plan.strip()
                script_code = repaired_resp.script_code.strip()
                ok, err_msg = execute_quant_script_subprocess(
                    script_code=script_code,
                    workspace=workspace,
                    data_files=data_files,
                    results_json_path=raw_output_path,
                    timeout_seconds=self.timeout_seconds,
                )

            if ok and raw_output_path.is_file():
                raw_payload = json.loads(raw_output_path.read_text(encoding="utf-8"))
                script_executed = True
            else:
                warnings_list.append(
                    f"Quant script execution failed after repair ({err_msg}); using deterministic fallback."
                )
        except Exception as exc:
            warnings_list.append(
                f"QuantAnalystAgent LLM/execution error ({exc}); using deterministic fallback."
            )
        finally:
            raw_output_path.unlink(missing_ok=True)

        fallback_charts: list[Path] = []
        if not script_executed:
            used_fallback = True
            raw_payload, fallback_charts = _run_deterministic_fallback_quant(
                files=files,
                workspace=workspace,
                project=project,
            )

        # Discover newly created PNG charts in assets/generated/ and register in asset_catalog.json
        new_pngs = sorted(
            p
            for p in workspace.assets_generated.glob("*.png")
            if p.name not in existing_pngs
        )
        for fp in fallback_charts:
            if fp.is_file() and fp not in new_pngs:
                new_pngs.append(fp)

        chart_meta_by_name: dict[str, dict[str, Any]] = {}
        for item in raw_payload.get("charts") or []:
            if isinstance(item, dict):
                fname = Path(str(item.get("filename") or item.get("path") or "")).name
                if fname:
                    chart_meta_by_name[fname] = item

        chart_artifacts: list[QuantChartArtifact] = []
        catalog = load_asset_catalog(workspace, project_id=project.id)
        existing_catalog_paths = {a.relative_path for a in catalog.assets}

        for png_path in new_pngs:
            width = 0
            height = 0
            try:
                from PIL import Image

                with Image.open(png_path) as img:
                    width, height = img.size
            except Exception:
                pass

            rel_path = f"assets/generated/{png_path.name}"
            meta = chart_meta_by_name.get(png_path.name, {})
            title = str(meta.get("title") or png_path.stem.replace("_", " ")).strip()
            desc = str(
                meta.get("description")
                or f"Quantitative chart generated from uploaded dataset ({title})"
            ).strip()
            chart_artifacts.append(
                QuantChartArtifact(
                    filename=png_path.name,
                    relative_path=rel_path,
                    title=title,
                    description=desc,
                    width=width,
                    height=height,
                )
            )
            if rel_path not in existing_catalog_paths:
                catalog.assets.append(
                    AssetItem(
                        filename=png_path.name,
                        source_file=",".join(p.name for p in files),
                        location_label="Quant Analysis (300 DPI)",
                        description=desc,
                        page_context=f"{title}. {analysis_plan}".strip(),
                        category="generated",
                        relative_path=rel_path,
                        width=width,
                        height=height,
                    )
                )
                existing_catalog_paths.add(rel_path)

        if chart_artifacts:
            save_asset_catalog(workspace, catalog)

        result = QuantAnalysisResult(
            project_id=project.id,
            datasets=dataset_profiles,
            analysis_plan=analysis_plan
            or "Automated descriptive statistics, growth/ratios, correlation, and OLS regression.",
            metrics=raw_payload.get("metrics")
            if isinstance(raw_payload.get("metrics"), dict)
            else {},
            descriptive_stats=raw_payload.get("descriptive_stats")
            if isinstance(raw_payload.get("descriptive_stats"), dict)
            else {},
            growth_and_ratios=raw_payload.get("growth_and_ratios")
            if isinstance(raw_payload.get("growth_and_ratios"), dict)
            else {},
            correlations=raw_payload.get("correlations")
            if isinstance(raw_payload.get("correlations"), dict)
            else {},
            regressions=raw_payload.get("regressions")
            if isinstance(raw_payload.get("regressions"), list)
            else [],
            key_findings=[
                str(f).strip()
                for f in (raw_payload.get("key_findings") or [])
                if str(f).strip()
            ],
            charts=chart_artifacts,
            script_executed=script_executed,
            repair_attempted=repair_attempted,
            used_deterministic_fallback=used_fallback,
            warnings=warnings_list,
        )
        save_quant_results(workspace, result)
        return result
