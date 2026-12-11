"""MCP Client connecting over stdio with roots, sampling, tool calls, and discovery verification."""

import asyncio
import json
import os
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import (
    CreateMessageRequestParams,
    CreateMessageResult,
    ListRootsResult,
    Root,
    TextContent,
)
import ollama

# Configuration
SERVER_SCRIPT = str(Path(__file__).resolve().parents[1] / "01_mcp_server" / "server.py")
PROJECT_DIR = Path(__file__).parent.resolve()

server_params = StdioServerParameters(
    command=sys.executable,
    args=[SERVER_SCRIPT],
)


# ROOTS — Tell the server which directories it can access
async def list_roots(context) -> ListRootsResult:
    """Limit the server's file access to this project directory."""
    return ListRootsResult(roots=[Root(uri=f"file://{PROJECT_DIR}", name=PROJECT_DIR.name)])


# SAMPLING — Handle LLM requests delegated from the server
async def handle_sampling(context, params: CreateMessageRequestParams) -> CreateMessageResult:
    """Fulfill server-delegated LLM sampling requests with the local Ollama model."""
    prompt = params.messages[0].content.text
    print("\n[Sampling] Server requested LLM task:")
    print(f"  Prompt preview: {prompt[:150]}...")

    model_used = os.environ.get("OLLAMA_MODEL", "gpt-oss:20b")
    res = ollama.chat(
        model=model_used,
        messages=[{"role": "user", "content": prompt}],
    )
    response_text = res["message"]["content"]

    print(f"  LLM Response: {response_text[:100]}...")
    return CreateMessageResult(
        role="assistant",
        content=TextContent(type="text", text=response_text),
        model=model_used,
    )


async def call_tool(session: ClientSession, tool_name: str, arguments: dict) -> dict:
    """Call a tool on an active ClientSession and return the parsed JSON result."""
    result = await session.call_tool(tool_name, arguments=arguments)
    return json.loads(result.content[0].text)


async def verify_connection(session: ClientSession) -> None:
    """Verify all expected tools, resources, and roots exist on the session."""
    print("=" * 60)
    print("MCP Connection Verification")
    print("=" * 60)

    tools_result = await session.list_tools()
    tool_names = [tool.name for tool in tools_result.tools]
    print(f"\nDiscovered {len(tool_names)} tools:")
    for tool in tools_result.tools:
        desc = (tool.description or "").replace("\n", " ")
        print(f"  - {tool.name}: {desc[:80]}...")

    assert "get_restaurant_info" in tool_names, "FAIL: get_restaurant_info not found!"
    assert "recommend_by_vibe" in tool_names, "FAIL: recommend_by_vibe not found!"
    assert "get_review" in tool_names, "FAIL: get_review not found!"
    print("\nAll required tools verified!")

    resources_result = await session.list_resources()
    print(f"\nDiscovered {len(resources_result.resources)} resources:")
    for resource in resources_result.resources:
        print(f"  - {resource.uri}: {resource.name}")

    roots_result = await list_roots(None)
    print(f"\nConfigured {len(roots_result.roots)} roots:")
    for root in roots_result.roots:
        print(f"  - {root.name}: {root.uri}")



async def demo_get_restaurant_info(session: ClientSession) -> None:
    """Demo 1: Look up a restaurant by name."""
    print("\n" + "-" * 60)
    print("Demo: get_restaurant_info('Iron & Embers')")
    print("-" * 60)
    data = await call_tool(session, "get_restaurant_info", {"restaurant_name": "Iron & Embers"})
    print(json.dumps(data, indent=2))


async def demo_recommend_by_vibe(session: ClientSession) -> None:
    """Demo 2: Find restaurants by vibe keyword."""
    print("\n" + "-" * 60)
    print("Demo: recommend_by_vibe('moody')")
    print("-" * 60)
    data = await call_tool(session, "recommend_by_vibe", {"vibe": "moody"})
    print(f"Vibe: {data['vibe_searched']}")
    print(f"Structured matches: {len(data['structured_matches'])}")
    for match in data["structured_matches"]:
        print(f"  - {match['name']} ({match['cuisine']}) - {match['rating']}/5")
    print(f"Raw text excerpts: {len(data['raw_text_excerpts'])}")


async def demo_get_review(session: ClientSession) -> None:
    """Demo 3: Retrieve a restaurant review."""
    print("\n" + "-" * 60)
    print("Demo: get_review('Iron & Embers')")
    print("-" * 60)
    data = await call_tool(session, "get_review", {"restaurant_name": "Iron & Embers"})
    print(json.dumps(data, indent=2))


async def main() -> None:
    """Run all demos sequentially using a single shared MCP session."""
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(
            read,
            write,
            sampling_callback=handle_sampling,
            list_roots_callback=list_roots,
        ) as session:
            await session.initialize()
            await demo_get_restaurant_info(session)
            await demo_recommend_by_vibe(session)
            await demo_get_review(session)
            await verify_connection(session)


if __name__ == "__main__":
    asyncio.run(main())
