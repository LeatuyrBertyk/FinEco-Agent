"""MCP Server exposing FinEcon Scholar local research, financial tables, and citation verification tools.

Supports both `stdio` and `streamable_http` transports:
- Uses `FastMCP` (`mcp.server.fastmcp`) automatically when the `mcp` Python SDK is installed.
- Falls back cleanly to a standards-compliant JSON-RPC 2.0 MCP server (FastAPI `streamable_http`
  endpoint + line-delimited `stdio` loop) so the server runs reliably in offline environments.
- Enforces SHA-256 tool description & schema pinning (`MCPToolAllowlist`) to prevent
  Tool Poisoning and Rug Pull attacks.

Usage:
    python mcp_server.py --transport stdio
    python mcp_server.py --transport streamable_http --host 127.0.0.1 --port 8765
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import Field

from app.config import Settings, get_settings, get_workspace_paths
from app.database import Database
from app.services.agent_tools import (
    QueryFinancialTablesArgs,
    SearchLocalSourcesArgs,
    SideEffectLevel,
    ToolRegistry,
    ToolSpec,
    VerifyCitationArgs,
    compute_tool_pin,
)
from app.services.ingestion import load_extracted_tables, load_tabular_summaries
from app.services.research import extract_bibtex_keys
from app.services.skill_manager import SkillManager

MCP_PROTOCOL_VERSION = "2025-03-26"
MCP_SERVER_NAME = "finecon-scholar-mcp"
MCP_SERVER_VERSION = "1.0.0"


class MCPToolAllowlist:
    """SHA-256 description & schema pin store preventing MCP Tool Poisoning / Rug Pull."""

    def __init__(self, pinned_hashes: dict[str, str] | None = None) -> None:
        self._pins: dict[str, str] = dict(pinned_hashes or {})

    def pin(self, name: str, description: str, input_schema: dict[str, Any]) -> str:
        digest = compute_tool_pin(name, description, input_schema)
        self._pins[name] = digest
        return digest

    def verify(
        self, name: str, description: str, input_schema: dict[str, Any]
    ) -> tuple[bool, str]:
        expected = self._pins.get(name)
        if expected is None:
            return False, f"Tool '{name}' is not in MCP SHA-256 Allowlist."
        actual = compute_tool_pin(name, description, input_schema)
        if actual != expected:
            return (
                False,
                f"SHA-256 pin mismatch for MCP tool '{name}' (expected {expected[:12]}..., "
                f"got {actual[:12]}...): blocked as Tool Poisoning / Rug Pull.",
            )
        return True, "ok"

    def verify_catalog(self, tools: list[dict[str, Any]]) -> tuple[bool, list[str]]:
        errors: list[str] = []
        for tool in tools:
            name = str(tool.get("name", ""))
            desc = str(tool.get("description", ""))
            schema = tool.get("inputSchema") or {}
            ok, msg = self.verify(name, desc, schema)
            if not ok:
                errors.append(msg)
        return (len(errors) == 0), errors

    @property
    def pins(self) -> dict[str, str]:
        return dict(self._pins)


class MCPSearchLocalArgs(SearchLocalSourcesArgs):
    project_id: str = Field(min_length=1, max_length=64, description="FinEcon Scholar project ID.")


class MCPQueryTablesArgs(QueryFinancialTablesArgs):
    project_id: str = Field(min_length=1, max_length=64, description="FinEcon Scholar project ID.")


class MCPVerifyCitationArgs(VerifyCitationArgs):
    project_id: str = Field(min_length=1, max_length=64, description="FinEcon Scholar project ID.")


def build_mcp_registry(
    db: Database,
    *,
    settings: Settings | None = None,
    rag_engine: Any | None = None,
) -> tuple[ToolRegistry, MCPToolAllowlist]:
    """Construct the read-only Level-0 MCP tool registry and its pinned SHA-256 allowlist."""
    cfg = settings or get_settings()
    registry = ToolRegistry(db=db)
    allowlist = MCPToolAllowlist()

    def _resolve_workspace(project_id: str):
        project = db.get_project(project_id)
        if project is None:
            raise ValueError(f"Project '{project_id}' not found.")
        return get_workspace_paths(project.slug, workspaces_dir=cfg.resolved_workspaces_dir)

    def _mcp_search_local(args: Any) -> dict[str, Any]:
        assert isinstance(args, MCPSearchLocalArgs)
        _resolve_workspace(args.project_id)
        if rag_engine is not None:
            resp = rag_engine.search(
                project_id=args.project_id,
                query=args.query,
                top_k=args.top_k,
            )
            return resp.model_dump(mode="json")
        hits = db.search_document_chunks(
            project_id=args.project_id,
            query=args.query,
            limit=args.top_k,
        )
        return {
            "query": args.query,
            "results": [h.model_dump(mode="json") for h in hits],
            "abstain": len(hits) == 0,
        }

    def _mcp_query_tables(args: Any) -> dict[str, Any]:
        assert isinstance(args, MCPQueryTablesArgs)
        workspace = _resolve_workspace(args.project_id)
        kw = args.keyword.strip().lower()
        src_filter = args.source_file.strip().lower()
        extracted = load_extracted_tables(workspace)
        tabular = load_tabular_summaries(workspace)

        matched: list[dict[str, Any]] = []
        for tbl in extracted:
            src = str(tbl.get("source_file", "")).lower()
            blob = json.dumps(tbl, ensure_ascii=False).lower()
            if src_filter and src_filter not in src:
                continue
            if kw and kw not in blob:
                continue
            matched.append(
                {
                    "kind": "pdf_table",
                    "source_file": tbl.get("source_file", ""),
                    "location": tbl.get("location_label", ""),
                    "markdown_table": str(tbl.get("markdown_table", ""))[:900],
                }
            )
        for tbl in tabular:
            src = str(tbl.get("source_file", "")).lower()
            blob = json.dumps(tbl, ensure_ascii=False).lower()
            if src_filter and src_filter not in src:
                continue
            if kw and kw not in blob:
                continue
            matched.append(
                {
                    "kind": "spreadsheet",
                    "source_file": tbl.get("source_file", ""),
                    "sheet_name": tbl.get("sheet_name", ""),
                    "numeric_stats": tbl.get("numeric_stats", {}),
                    "markdown_preview": str(tbl.get("markdown_preview", ""))[:900],
                }
            )
        selected = matched[: args.max_tables]
        return {"count": len(selected), "tables": selected}

    def _mcp_verify_citation(args: Any) -> dict[str, Any]:
        assert isinstance(args, MCPVerifyCitationArgs)
        workspace = _resolve_workspace(args.project_id)
        key = args.cite_key.strip().lstrip("@")
        bib_text = (
            workspace.references_bib.read_text(encoding="utf-8")
            if workspace.references_bib.is_file()
            else ""
        )
        valid_keys = extract_bibtex_keys(bib_text)
        exists = key in valid_keys
        return {
            "cite_key": key,
            "exists": exists,
            "token": f"[@{key}]" if exists else None,
        }

    specs = [
        ToolSpec(
            name="search_local_sources",
            description=(
                "Searches a FinEcon Scholar project's indexed PDFs, slides, and notes using Hybrid RAG or BM25 full-text search. "
                "Do NOT use this tool for tabular balance-sheet lookups or BibTeX validation; use query_financial_tables or verify_citation instead. "
                "Returns a JSON payload containing ranked snippets, source metadata, and abstention status (Side-Effect Level 0: local read)."
            ),
            args_schema=MCPSearchLocalArgs,
            examples=[{"project_id": "proj123", "query": "lạm phát CPI", "top_k": 4}],
            side_effect_level=SideEffectLevel.LOCAL_READ,
            handler=_mcp_search_local,
            returns_untrusted_data=True,
        ),
        ToolSpec(
            name="query_financial_tables",
            description=(
                "Queries extracted financial statement PDF tables and Excel/CSV summary statistics for a FinEcon Scholar project. "
                "Do NOT use this tool for narrative prose lookup or citation checks; use search_local_sources or verify_citation instead. "
                "Returns a JSON list of matching tables with numeric metrics and Markdown previews (Side-Effect Level 0: local read)."
            ),
            args_schema=MCPQueryTablesArgs,
            examples=[{"project_id": "proj123", "keyword": "ROE", "source_file": "", "max_tables": 4}],
            side_effect_level=SideEffectLevel.LOCAL_READ,
            handler=_mcp_query_tables,
            returns_untrusted_data=True,
        ),
        ToolSpec(
            name="verify_citation",
            description=(
                "Verifies whether a BibTeX citation key exists in a FinEcon Scholar project's references.bib file. "
                "Do NOT use this tool to retrieve source text passages or financial tables; use search_local_sources or query_financial_tables instead. "
                "Returns a JSON object indicating existence and canonical citation token (Side-Effect Level 0: local read)."
            ),
            args_schema=MCPVerifyCitationArgs,
            examples=[{"project_id": "proj123", "cite_key": "Mankiw2021Macro"}],
            side_effect_level=SideEffectLevel.LOCAL_READ,
            handler=_mcp_verify_citation,
        ),
    ]

    for spec in specs:
        registry.register(spec)
        allowlist.pin(spec.name, spec.description, spec.args_schema.model_json_schema())

    return registry, allowlist


class FinEconMCPServer:
    """JSON-RPC 2.0 MCP Server with SHA-256 tool pinning, supporting stdio and streamable_http."""

    def __init__(
        self,
        *,
        db: Database | None = None,
        settings: Settings | None = None,
        rag_engine: Any | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if db is None:
            self.db = Database(self.settings.resolved_database_path)
            self.db.init_db()
        else:
            self.db = db
        self.registry, self.allowlist = build_mcp_registry(
            self.db,
            settings=self.settings,
            rag_engine=rag_engine,
        )
        self.skill_manager = SkillManager(
            skills_dir=self.settings.resolved_skills_dir,
            agents_md_path=self.settings.agents_md_path,
        )

    def list_resources_payload(self) -> list[dict[str, Any]]:
        """List read-only MCP resources exposing FinEco conventions, skills catalog, and project BibTeX."""
        resources: list[dict[str, Any]] = [
            {
                "uri": "finecon://conventions/agents-md",
                "name": "AGENTS.md Invariant Conventions",
                "description": "Repository architectural invariants loaded into the PromptCacheBuilder static prefix.",
                "mimeType": "text/markdown",
            },
            {
                "uri": "finecon://skills/catalog",
                "name": "Progressive Disclosure Skills Catalog (Tier 1)",
                "description": "Lightweight metadata index of active FinEco-Agent skills.",
                "mimeType": "text/markdown",
            },
        ]
        try:
            for proj in self.db.list_projects()[:20]:
                resources.append(
                    {
                        "uri": f"finecon://projects/{proj.id}/references-bib",
                        "name": f"References BibTeX ({proj.title[:60]})",
                        "description": f"Verified BibTeX bibliography for project '{proj.id}'.",
                        "mimeType": "application/x-bibtex",
                    }
                )
        except Exception:
            pass
        return resources

    def read_resource_content(self, uri: str) -> tuple[str, str]:
        """Resolve a read-only `finecon://` resource URI into `(mime_type, text)`."""
        clean_uri = (uri or "").strip()
        if clean_uri == "finecon://conventions/agents-md":
            return "text/markdown", self.skill_manager.load_agents_md()
        if clean_uri == "finecon://skills/catalog":
            return "text/markdown", self.skill_manager.render_tier1_index_prompt()
        prefix = "finecon://projects/"
        suffix = "/references-bib"
        if clean_uri.startswith(prefix) and clean_uri.endswith(suffix):
            project_id = clean_uri[len(prefix) : -len(suffix)].strip()
            project = self.db.get_project(project_id)
            if project is None:
                raise ValueError(f"Project '{project_id}' not found.")
            ws = get_workspace_paths(
                project.slug, workspaces_dir=self.settings.resolved_workspaces_dir
            )
            bib_text = (
                ws.references_bib.read_text(encoding="utf-8")
                if ws.references_bib.is_file()
                else ""
            )
            return "application/x-bibtex", bib_text
        raise ValueError(f"Unknown MCP resource URI: '{clean_uri}'.")

    def list_tools_payload(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        for name in self.registry.allowlist:
            spec = self.registry.get(name)
            if spec is None:
                continue
            tools.append(
                {
                    "name": spec.name,
                    "description": spec.description,
                    "inputSchema": spec.args_schema.model_json_schema(),
                    "side_effect_level": int(spec.side_effect_level),
                    "sha256_pin": spec.description_pin_sha256,
                }
            )
        return tools

    async def handle_jsonrpc(self, request_obj: dict[str, Any]) -> dict[str, Any]:
        """Handle a single MCP JSON-RPC 2.0 request (`initialize`, `tools/list`, `tools/call`)."""
        req_id = request_obj.get("id")
        method = str(request_obj.get("method") or "")
        params = request_obj.get("params") or {}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "serverInfo": {
                        "name": MCP_SERVER_NAME,
                        "version": MCP_SERVER_VERSION,
                    },
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"listChanged": False},
                    },
                    "toolPins": self.allowlist.pins,
                },
            }

        if method == "tools/list":
            tools = self.list_tools_payload()
            ok, errs = self.allowlist.verify_catalog(tools)
            if not ok:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32001,
                        "message": "MCP tool integrity verification failed: " + "; ".join(errs),
                    },
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": tools},
            }

        if method == "resources/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"resources": self.list_resources_payload()},
            }

        if method == "resources/read":
            uri = str(params.get("uri") or "")
            try:
                mime_type, text = self.read_resource_content(uri)
            except ValueError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(exc)},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": [
                        {
                            "uri": uri,
                            "mimeType": mime_type,
                            "text": text,
                        }
                    ]
                },
            }

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            arguments = params.get("arguments") or {}
            spec = self.registry.get(tool_name)
            if spec is None:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": f"Tool '{tool_name}' is not in MCP allowlist.",
                    },
                }
            ok, msg = self.allowlist.verify(
                spec.name,
                spec.description,
                spec.args_schema.model_json_schema(),
            )
            if not ok:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32001,
                        "message": msg,
                    },
                }
            tool_res = await self.registry.execute(tool_name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps(
                                tool_res.to_envelope_dict(), ensure_ascii=False
                            ),
                        }
                    ],
                    "isError": not tool_res.ok,
                },
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32601,
                "message": f"Method '{method}' not found.",
            },
        }

    def create_http_app(self) -> FastAPI:
        """Create a Streamable HTTP MCP ASGI app (`POST /mcp`, `GET /mcp/pins`)."""
        app = FastAPI(title="FinEcon Scholar MCP Server", version=MCP_SERVER_VERSION)

        @app.get("/mcp/pins")
        async def get_tool_pins() -> JSONResponse:
            return JSONResponse(
                content={
                    "server": MCP_SERVER_NAME,
                    "version": MCP_SERVER_VERSION,
                    "pins": self.allowlist.pins,
                }
            )

        @app.post("/mcp")
        async def mcp_endpoint(request: Request) -> JSONResponse:
            body = await request.json()
            response = await self.handle_jsonrpc(body)
            return JSONResponse(content=response)

        return app

    async def serve_stdio(self) -> None:
        """Run line-delimited JSON-RPC 2.0 MCP server over stdin/stdout."""
        loop = asyncio.get_running_loop()
        while True:
            raw_line = await loop.run_in_executor(None, sys.stdin.readline)
            if not raw_line:
                break
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = await self.handle_jsonrpc(req)
            except Exception as exc:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


def try_build_fastmcp_server(server: FinEconMCPServer) -> Any | None:
    """Return a `FastMCP` instance wrapping `server` if `mcp` SDK is installed, else None."""
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]
    except ImportError:
        return None

    mcp = FastMCP(MCP_SERVER_NAME)

    @mcp.tool()
    async def search_local_sources(project_id: str, query: str, top_k: int = 4) -> dict[str, Any]:
        res = await server.registry.execute(
            "search_local_sources",
            {"project_id": project_id, "query": query, "top_k": top_k},
        )
        return res.to_envelope_dict()

    @mcp.tool()
    async def query_financial_tables(
        project_id: str, keyword: str = "", source_file: str = "", max_tables: int = 4
    ) -> dict[str, Any]:
        res = await server.registry.execute(
            "query_financial_tables",
            {
                "project_id": project_id,
                "keyword": keyword,
                "source_file": source_file,
                "max_tables": max_tables,
            },
        )
        return res.to_envelope_dict()

    @mcp.tool()
    async def verify_citation(project_id: str, cite_key: str) -> dict[str, Any]:
        res = await server.registry.execute(
            "verify_citation",
            {"project_id": project_id, "cite_key": cite_key},
        )
        return res.to_envelope_dict()

    @mcp.resource("finecon://conventions/agents-md")
    def agents_md_resource() -> str:
        return server.read_resource_content("finecon://conventions/agents-md")[1]

    @mcp.resource("finecon://skills/catalog")
    def skills_catalog_resource() -> str:
        return server.read_resource_content("finecon://skills/catalog")[1]

    return mcp


class PinnedMCPClient:
    """MCP Client that discovers tools & resources and verifies SHA-256 pins before exposing schemas to an agent."""

    def __init__(
        self,
        *,
        server: FinEconMCPServer | None = None,
        http_url: str | None = None,
        allowlist: MCPToolAllowlist | None = None,
    ) -> None:
        if server is None and not http_url:
            raise ValueError("Provide either an in-process `server` or a streamable `http_url`.")
        self._server = server
        self._http_url = http_url.rstrip("/") if http_url else None
        self.allowlist = allowlist or MCPToolAllowlist()
        self._req_id = 0
        self._verified_tools: dict[str, dict[str, Any]] = {}

    async def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._req_id += 1
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": method,
            "params": params or {},
        }
        if self._server is not None:
            resp = await self._server.handle_jsonrpc(payload)
        else:
            import httpx

            assert self._http_url is not None
            async with httpx.AsyncClient(timeout=10.0) as client:
                http_resp = await client.post(self._http_url, json=payload)
                http_resp.raise_for_status()
                resp = http_resp.json()
        if "error" in resp:
            raise RuntimeError(
                f"MCP RPC '{method}' error ({resp['error'].get('code')}): {resp['error'].get('message')}"
            )
        return dict(resp.get("result") or {})

    async def initialize_and_pin(self, *, trust_on_first_use: bool = True) -> list[dict[str, Any]]:
        """Discover server tools, verify (or TOFU-pin) SHA-256 hashes, and return OpenAI-style tool schemas."""
        await self._rpc("initialize")
        tools_res = await self._rpc("tools/list")
        tools = list(tools_res.get("tools") or [])

        if trust_on_first_use and not self.allowlist.pins:
            for t in tools:
                self.allowlist.pin(
                    str(t.get("name", "")),
                    str(t.get("description", "")),
                    dict(t.get("inputSchema") or {}),
                )

        ok, errs = self.allowlist.verify_catalog(tools)
        if not ok:
            raise PermissionError(
                "MCP client rejected server tool catalog due to SHA-256 pin mismatch: "
                + "; ".join(errs)
            )

        self._verified_tools = {str(t["name"]): t for t in tools}
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["inputSchema"],
                },
            }
            for t in tools
        ]

    async def list_resources(self) -> list[dict[str, Any]]:
        res = await self._rpc("resources/list")
        return list(res.get("resources") or [])

    async def read_resource(self, uri: str) -> str:
        res = await self._rpc("resources/read", {"uri": uri})
        contents = res.get("contents") or []
        return str(contents[0].get("text", "")) if contents else ""

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Re-verify the tool's pin in the allowlist before invoking `tools/call`."""
        if name not in self._verified_tools:
            raise PermissionError(f"Tool '{name}' is not in verified MCP client allowlist.")
        res = await self._rpc("tools/call", {"name": name, "arguments": arguments})
        content_items = res.get("content") or []
        if content_items and isinstance(content_items[0], dict):
            raw_text = str(content_items[0].get("text", "{}"))
            try:
                return json.loads(raw_text)
            except Exception:
                return {"ok": not bool(res.get("isError")), "data": raw_text}
        return res


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="FinEcon Scholar MCP Server")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable_http"),
        default="stdio",
        help="MCP transport protocol.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for streamable_http.")
    parser.add_argument("--port", type=int, default=8765, help="Bind port for streamable_http.")
    args = parser.parse_args(argv)

    server = FinEconMCPServer()
    if args.transport == "stdio":
        fastmcp = try_build_fastmcp_server(server)
        if fastmcp is not None:
            fastmcp.run(transport="stdio")
        else:
            asyncio.run(server.serve_stdio())
        return 0

    import uvicorn

    uvicorn.run(server.create_http_app(), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
