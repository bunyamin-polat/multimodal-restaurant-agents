# Multimodal Restaurant Agents

**Connoisseur Companion** recommends restaurants and recipes. It turns plain restaurant
descriptions and food photos into structured data with local models, searches text and images
together, lets six specialized agents work out a recommendation, and offers its data to any
app through the Model Context Protocol (MCP).

Everything runs on your computer with **Ollama** (`gpt-oss:20b`, and `qwen3.8:27b` for images),
**Sentence-Transformers**, **CLIP**, **ChromaDB**, **LangChain / LangGraph**,
**FastMCP**, and **Gradio**.

![Connoisseur Companion: the MCP host app answers a question with a tool](assets/screenshot.png)

---

## System Architecture

```
Unstructured Text + Food & Review Photos
        │
        ▼
[01 Structured data]
  ├─ 01_structure_restaurant_data: one-shot extraction + Pydantic validation + LLM auto-repair
  │                                 ──► data/restaurants_structured.json (210 restaurants)
  ├─ 02_process_multimodal_data:   vision-LLM captions for food and review photos
  │                                 ──► data/recipes_with_captions.json (109)
  │                                 ──► data/user_reviews_with_captions.json (10)
  └─ restaurant_data_manager.py:   CLI knowledge-base manager (.bak backups + unittest)
        │
        ▼
[02 Multimodal RAG]
  ├─ 01_build_vector_index:        two Chroma collections — MiniLM (384-d) + CLIP ViT-B/32 (512-d)
  ├─ 02_retrieval_and_filtering:   semantic search + metadata filtering (text→text, image→image)
  └─ 03_fusion_ranking:            score calibration (1 - distance, min-max) + weighted late fusion
        │
        ▼
[03 Multi-agent system]
  ├─ 01_specialized_agents:        6 agents (profile, RAG retriever, trend, style, nutrition, synthesizer)
  ├─ 02_multi_agent_workflow:      4-phase workflow, sequential and parallel
  └─ 03_chatbot_interface:         intent classification, preference extraction, 4-tab Gradio UI
        │
        ▼
[04 MCP integration]
  ├─ 01_mcp_server:                FastMCP server (`culinary-map://california` resource + 3 tools)
  ├─ 02_mcp_client:                stdio MCP client (roots, sampling handler, discovery check)
  └─ 03_mcp_host_app:              Gradio MCP host app (tools bound at start + ReAct agent loop)
```

Module 01 calls the models for every record: the 210 restaurant descriptions go through
`gpt-oss:20b`, and the 109 food photos and the review photos through `qwen3.8:27b`. All later
modules read the results that module 01 wrote to `data/`.

---

## Project Structure

```text
.
├── 01_structured_data/
│   ├── 01_structure_restaurant_data.ipynb
│   ├── 02_process_multimodal_data.ipynb
│   └── restaurant_data_manager.py
├── 02_multimodal_rag/
│   ├── 01_build_vector_index.ipynb
│   ├── 02_retrieval_and_filtering.ipynb
│   └── 03_fusion_ranking.ipynb
├── 03_multi_agent_system/
│   ├── 01_specialized_agents.ipynb
│   ├── 02_multi_agent_workflow.ipynb
│   └── 03_chatbot_interface.ipynb
├── 04_mcp_integration/
│   ├── 01_mcp_server/            # server.py (the one MCP server) + check_server.py
│   ├── 02_mcp_client/            # client.py
│   └── 03_mcp_host_app/          # app.py
├── assets/                       # the screenshot
├── data/                         # see below
├── pyproject.toml                # dependencies
└── uv.lock                       # exact versions
```

### Data

| File | What it is | Written by |
| --- | --- | --- |
| `california_culinary_map.txt` | 210 restaurant descriptions in plain text | sample data |
| `recipes.json`, `recipe_images/` | 109 recipes and one photo per recipe | sample data |
| `user_reviews.json` | 10 user reviews with photo links | sample data |
| `review_images/` | the 9 review photos, one file per photo link | sample data |
| `restaurants_structured.json` | the 210 restaurants as structured JSON | `01_structured_data/01_...` |
| `recipes_with_captions.json` | the recipes with a description of each photo | `01_structured_data/02_...` |
| `user_reviews_with_captions.json` | the reviews with descriptions of their photos | `01_structured_data/02_...` |
| `chroma_multimodal/` | the text and image vector collections | `02_multimodal_rag/01_...` |
| `mcp_sample/` | a 20-restaurant sample and 10 reviews that the MCP server serves | sample data |

---

## Quick Start

The project is a [uv](https://docs.astral.sh/uv/) project: `pyproject.toml` lists the
dependencies, and `uv.lock` pins every version.

```bash
# Create the project environment (.venv) from uv.lock
uv sync

# Run the unit tests of the knowledge-base manager (or add --cli for the interactive manager)
cd 01_structured_data && uv run python restaurant_data_manager.py -v && cd ..

# Check the MCP server and the MCP client
uv run python 04_mcp_integration/01_mcp_server/check_server.py
uv run python 04_mcp_integration/02_mcp_client/client.py

# Launch the Gradio MCP host app
uv run python 04_mcp_integration/03_mcp_host_app/app.py
```

Run the notebooks in order (01, then 02, then 03): each module reads what the module before it
wrote. Choose the `.venv` Python kernel in your editor, or run a notebook from its folder with
`uv run jupyter nbconvert --to notebook --execute --inplace <notebook>`.

---

## License

The code and the notebooks are under the [MIT License](LICENSE). The sample data in `data/`
(the restaurant descriptions, recipes, reviews, and photos) is not covered by it.
