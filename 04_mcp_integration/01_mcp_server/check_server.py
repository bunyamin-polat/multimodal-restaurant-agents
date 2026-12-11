"""Check the MCP server: call one tool and print the result."""

import asyncio
from pathlib import Path
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def run_test() -> None:
    server_script = str(Path(__file__).parent / "server.py")
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[server_script],
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "get_restaurant_info",
                arguments={"restaurant_name": "Iron"},
            )

            print(result.content[0].text)


if __name__ == "__main__":
    asyncio.run(run_test())
