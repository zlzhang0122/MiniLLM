"""Expose MiniLLM's local CLI tools over MCP stdio."""
import argparse
import json
import sys

from .cli import build, tool_catalog


async def serve(catalog):
    import anyio
    from mcp import types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server

    server = Server("minillm")
    tools = {entry["name"]: types.Tool(**entry) for entry in catalog}

    @server.list_tools()
    async def list_tools():
        return list(tools.values())

    @server.call_tool(validate_input=False)  # CLI validation preserves structured errors.
    async def call_tool(name, arguments):
        if name not in tools:
            raise ValueError(f"未开放的工具 {name}")
        # Isolate model memory, RNG, thread settings and stdout from the protocol.
        request = json.dumps({"name": name, "arguments": arguments}, allow_nan=False)
        process = await anyio.run_process(
            [sys.executable, "-m", "minillm", "call", "--json"],
            input=request.encode(), stderr=None, check=False,
        )
        if not process.stdout:
            raise RuntimeError(f"MiniLLM 子进程未返回结果，退出码 {process.returncode}")
        text = process.stdout.decode("utf-8").strip()
        result = json.loads(text)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=text)],
            structuredContent=result, isError=not result["success"],
        )

    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def main():
    _, commands = build()
    catalog = tool_catalog(commands)
    parser = argparse.ArgumentParser(prog="minillm-mcp", description=__doc__, allow_abbrev=False)
    parser.add_argument("--tool", choices=[entry["name"] for entry in catalog], action="append",
                        help="仅开放指定工具，可重复传入，默认开放全部工具")
    args = parser.parse_args()
    if args.tool:
        catalog = [entry for entry in catalog if entry["name"] in args.tool]
    try:
        import anyio
        import mcp.server
    except ModuleNotFoundError as exc:
        parser.error(f"缺少 {exc.name}，请安装 python -m pip install -e '.[mcp]'")
    anyio.run(serve, catalog)


if __name__ == "__main__":
    main()
