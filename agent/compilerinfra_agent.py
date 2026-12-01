"""Stdio MCP, a persistent JSON-lines CLI, and one-shot SDK actions."""

import argparse
import asyncio
import json
from pathlib import Path
import sys
from compilerinfra_dev.actions import Catalog
from compilerinfra_dev.scope import Scope
from compilerinfra_dev.workspace import workspace_gc


def _run_workspace_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="compilerinfra-dev workspace",
        description="Manage development git worktrees safely.",
    )
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="subcommand", required=True)
    gc_parser = sub.add_parser(
        "gc",
        help="Remove clean linked git worktrees whose branches are already merged",
    )
    gc_parser.add_argument("root", nargs="?", type=Path, default=None, help="Worktree directory root to scan")
    gc_parser.add_argument("--root", dest="root_opt", type=Path, default=None, help="Worktree directory root to scan")
    gc_parser.add_argument("--target", default="main", help="Target branch ref to verify merge ancestry against")
    gc_parser.add_argument("--exclude", action="append", default=[], help="Worktree name or path prefix to preserve")
    gc_parser.add_argument("--dry-run", action="store_true", help="Report removable worktrees without deleting")
    parsed = parser.parse_args(argv)
    target_root = parsed.root_opt or parsed.root or parsed.workspace
    report = workspace_gc(
        target_root,
        target=parsed.target,
        exclude=parsed.exclude,
        dry_run=parsed.dry_run,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _run_verify_spec_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="compilerinfra-dev verify-spec",
        description="Verify fenced code blocks in a Markdown design spec against a compiler boundary.",
    )
    parser.add_argument("--library", type=Path)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--profile", choices=["runtime", "development"], default="development"
    )
    parser.add_argument("--compiler", default="base")
    parser.add_argument("markdown_path", type=Path, help="Markdown specification file")
    parser.add_argument("--exit", "--exit-name", dest="exit_name", required=True, help="Target exit name")
    parser.add_argument("--through", required=True, help="Boundary to verify (e.g. kir@canonical)")
    parser.add_argument("--fence", default="python", help="Fenced block language tag (default: python)")
    parser.add_argument("--section", default=None, help="Optional Markdown section heading filter")
    parsed = parser.parse_args(argv)
    scope = Scope(
        parsed.workspace,
        parsed.output_dir or parsed.workspace / ".work" / "development",
        parsed.library,
        parsed.profile,
    )
    try:
        report = scope.verify_spec(
            parsed.markdown_path,
            parsed.exit_name,
            parsed.through,
            id=parsed.compiler,
            fence=parsed.fence,
            section=parsed.section,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        scope.close()


def options():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Common one-shot actions: layout, components, inspect, explain, "
            "doctor, bench-list, bench-describe <workload>, verify-spec <md> --exit <exit> --through <boundary>, "
            "workspace gc [root], compile, derive, compare, impact."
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
    argv = sys.argv[1:]
    if "workspace" in argv:
        idx = argv.index("workspace")
        if idx == 0 or (idx >= 2 and argv[0] == "--workspace"):
            raise SystemExit(_run_workspace_cli(argv[:idx] + argv[idx + 1 :]))
    if "verify-spec" in argv:
        idx = argv.index("verify-spec")
        tail = argv[idx + 1 :]
        if not (len(tail) == 1 and tail[0].lstrip().startswith("{")):
            raise SystemExit(_run_verify_spec_cli(argv[:idx] + tail))
    asyncio.run(host(False))


if __name__ == "__main__":
    cli()
