"""Stdio MCP, a persistent JSON-lines CLI, and one-shot SDK actions."""

import argparse
import asyncio
import json
from pathlib import Path
import sys
from compilerinfra_dev.actions import Catalog
from compilerinfra_dev.scope import Scope


def options():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Common one-shot actions: doctor, bench-list, bench-describe <workload>, "
            "compile, inspect readiness, inspect parity, derive, compare, explain, impact."
        ),
    )
    parser.add_argument("--library", type=Path)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--profile", choices=["runtime", "development"], default="development"
    )
    parser.add_argument("action", nargs="?")
    parser.add_argument("arguments", nargs="?", default="{}")
    parser.add_argument("extra_arguments", nargs="?")
    return parser.parse_args()


def _parse_cli_arguments(raw_args: str, schema: dict | None, action_name: str):
    props = (schema or {}).get("properties") or {}
    req = [k for k in ((schema or {}).get("required") or ()) if k in props]
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError as exc:
        if len(req) == 1 and props[req[0]].get("type") == "string":
            return {req[0]: raw_args}
        str_props = [k for k, v in props.items() if v.get("type") == "string"]
        if len(props) == 1 and len(str_props) == 1:
            return {str_props[0]: raw_args}
        expected = ", ".join(props.keys()) or "{}"
        raise ValueError(
            f"action {action_name!r} expects a JSON object (fields: {expected}); got {raw_args!r}"
        ) from exc
    if isinstance(parsed, str) and len(req) == 1 and props[req[0]].get("type") == "string":
        return {req[0]: parsed}
    return parsed


async def host(mcp):
    opts = options()
    scope = Scope(
        opts.workspace,
        opts.output_dir or opts.workspace / ".work" / "development",
        opts.library,
        opts.profile,
    )
    catalog = Catalog(scope)
    lock = asyncio.Lock()

    async def invoke(name, args):
        async with lock:
            return await catalog.invoke(name, args)

    try:
        if opts.action:
            act_name = opts.action
            raw_args = opts.arguments
            if act_name == "inspect" and raw_args in ("parity", "readiness"):
                act_name = f"inspect-{raw_args}"
                raw_args = opts.extra_arguments or "{}"
            schema = catalog.schemas().get(act_name, {}).get("parameters")
            value = await invoke(act_name, _parse_cli_arguments(raw_args, schema, act_name))
            print(
                value
                if isinstance(value, str)
                else json.dumps(value, ensure_ascii=False)
            )
        elif mcp:
            from mcp.server import Server
            from mcp.server.lowlevel.server import NotificationOptions
            from mcp.server.stdio import stdio_server
            from mcp.types import TextContent, Tool

            server = Server("compilerinfra")

            @server.list_tools()
            async def tools():
                return [
                    Tool(
                        name=id,
                        description=s["description"] or id,
                        inputSchema=s["parameters"],
                    )
                    for id, s in catalog.schemas().items()
                ]

            @server.call_tool()
            async def call(name, arguments):
                value = await invoke(name, arguments)
                if name in {"derive", "adopt", "revert", "discard"}:
                    await server.request_context.session.send_tool_list_changed()
                return [
                    TextContent(type="text", text=json.dumps(value, ensure_ascii=False))
                ]

            async with stdio_server() as (reader, writer):
                await server.run(
                    reader,
                    writer,
                    server.create_initialization_options(
                        notification_options=NotificationOptions(tools_changed=True)
                    ),
                )
        else:
            for line in sys.stdin:
                try:
                    req = json.loads(line)
                    result = {
                        "result": await invoke(req["action"], req.get("arguments", {}))
                    }
                except Exception as exc:
                    result = {"error": str(exc)}
                print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        scope.close()


def main():
    asyncio.run(host(True))


def cli():
    asyncio.run(host(False))


if __name__ == "__main__":
    cli()
