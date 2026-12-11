"""Full MCP Host Application: Gradio Chat UI + ReAct Agent Loop + Dynamic MCP Tool Discovery."""

import os
from pathlib import Path
import sys

from fastmcp.client import Client, PythonStdioTransport
import gradio as gr
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_ollama import ChatOllama

# Configuration
SERVER_SCRIPT = str(Path(__file__).resolve().parents[1] / "01_mcp_server" / "server.py")
SYSTEM_PROMPT = """You are Connoisseur Companion, an AI guide to California's restaurant scene.
You have access to a database of California restaurants and can help users discover great dining experiences.

You have the following tools available:
- Use `get_restaurant_info` to look up specific restaurants by name and retrieve details such as cuisine, neighborhood, rating, price range, signature dish, and vibes.
- Use `recommend_by_vibe` to find restaurants matching a mood or atmosphere (e.g., romantic, moody, lively, zen, sun-drenched, casual).
- Use `get_review` to retrieve detailed diner reviews of restaurants, including review text and photo descriptions.

Always use the appropriate tool to answer user questions accurately. Keep responses concise, structured, and engaging (around 100-140 words) so key details—neighborhood, cuisine, rating, price range, vibe, and signature dish—are easy to read at a glance. If the user asks follow-up questions, use tools to gather additional details before responding."""


def make_model() -> ChatOllama:
    """Create a fresh LLM instance backed by local Ollama."""
    return ChatOllama(
        model=os.environ.get("OLLAMA_MODEL", "gpt-oss:20b"),
        base_url=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"),
        temperature=0.4,
    )


async def chat_with_agent(user_message: str, history: list) -> str:
    """Connect to the MCP server, discover tools dynamically, and run a ReAct loop."""
    transport = PythonStdioTransport(script_path=SERVER_SCRIPT, python_cmd=sys.executable)

    async with Client(transport) as client:
        mcp_tools = await client.list_tools()

        openai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description or "",
                    "parameters": t.inputSchema,
                },
            }
            for t in mcp_tools
        ]

        model = make_model().bind_tools(openai_tools)

        messages = [SystemMessage(content=SYSTEM_PROMPT)]
        for msg in history:
            role = msg.get("role", "") if isinstance(msg, dict) else ""
            content = msg.get("content", "") if isinstance(msg, dict) else ""
            if isinstance(content, list):
                content = " ".join(
                    b.get("text", "") if isinstance(b, dict) else str(b) for b in content
                )
            if role == "user" and content:
                messages.append(HumanMessage(content=str(content)))
            elif role == "assistant" and content:
                messages.append(AIMessage(content=str(content)))
        messages.append(HumanMessage(content=user_message))

        for _ in range(10):
            response = await model.ainvoke(messages)
            messages.append(response)

            if not response.tool_calls:
                raw = response.content
                if isinstance(raw, list):
                    return " ".join(
                        b.get("text", "") if isinstance(b, dict) else str(b)
                        for b in raw
                    )
                return str(raw)

            for tool_call in response.tool_calls:
                result = await client.call_tool(tool_call["name"], tool_call["args"])
                tool_output = (
                    " ".join(
                        item.text if hasattr(item, "text") else str(item)
                        for item in result.content
                    )
                    if getattr(result, "content", None)
                    else "(no result)"
                )
                messages.append(ToolMessage(content=tool_output, tool_call_id=tool_call["id"]))

        return "I wasn't able to complete that request. Please try again."


async def handle_chat(user_message, history):
    if history is None:
        history = []
    if not user_message or not str(user_message).strip():
        yield history
        return

    history = list(history) + [
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": "Thinking..."},
    ]
    yield history

    response_text = await chat_with_agent(user_message, history[:-2])
    history[-1] = {"role": "assistant", "content": response_text}
    yield history


with gr.Blocks(title="Connoisseur Companion") as demo:
    gr.Markdown(
        "# Connoisseur Companion\n"
        "Your AI guide to California's restaurant scene. Ask me about restaurants by name, cuisine, or vibe!"
    )

    chatbot = gr.Chatbot(height=500, latex_delimiters=[])
    msg_input = gr.Textbox(
        label="Ask about restaurants",
        placeholder='e.g., "Find me a moody spot in DTLA" or "Tell me about Sakura Garden"',
    )

    with gr.Row():
        btn1 = gr.Button("Find moody restaurants", size="sm")
        btn2 = gr.Button("Tell me about Iron & Embers", size="sm")
        btn3 = gr.Button("Zen dining in Little Tokyo?", size="sm")

    msg_input.submit(handle_chat, [msg_input, chatbot], [chatbot])
    msg_input.submit(lambda: "", None, msg_input)

    btn1.click(handle_chat, [gr.State("Find me some moody restaurants"), chatbot], [chatbot])
    btn2.click(handle_chat, [gr.State("Tell me about Iron & Embers"), chatbot], [chatbot])
    btn3.click(
        handle_chat,
        [gr.State("What's a zen dining experience in Little Tokyo?"), chatbot],
        [chatbot],
    )


if __name__ == "__main__":
    print("Starting Connoisseur Companion...")
    enable_share = os.environ.get("GRADIO_SHARE", "false").lower() == "true"
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    demo.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=enable_share,
        theme=gr.themes.Soft(),
    )
