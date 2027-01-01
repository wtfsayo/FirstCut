"""Local stdio only. Run with the same filesystem permissions as the CLI."""

from . import api


def main():
    try:
        from mcp.server.fastmcp import FastMCP
    except ModuleNotFoundError as exc:
        if exc.name != "mcp":
            raise
        raise SystemExit("Install FirstCut with the mcp extra: uv sync --extra mcp") from exc

    server = FastMCP(
        "FirstCut",
        instructions="Use absolute local paths. Ask before web research or replacing existing renders.",
    )
    for operation in (api.analyze, api.edit, api.research, api.review, api.render):
        server.add_tool(operation)
    server.run(transport="stdio")
