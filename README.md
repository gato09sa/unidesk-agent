# UniDesk – Yachay Tech student help desk agent

A LangChain + LangGraph agent, running fully locally on open-weight models (Ollama), that answers
student questions about Yachay Tech's official regulations (RAG with citations) and the 2026
academic calendar (tool use), routes each request to the right path, and hands off to a human
office when it cannot find a reliable answer.

Team: José Reinoso, Aldrin Chavez · AI Agents course, 2026

## Run it (under 5 commands)

```bash
ollama pull qwen2.5:3b && ollama pull embeddinggemma        # 1. models (~2.6 GB)
pip install -r requirements.txt                              # 2. dependencies (Python 3.11+)
python -m src.ingest                                         # 3. build the vector store (once, ~5 min on CPU)
python -m src.app                                            # 4. chat in the terminal
# streamlit run src/streamlit_app.py                         #    or the web UI (optional)
```

Set `UNIDESK_TODAY=2026-12-01` to fix "today" for reproducible calendar answers.

## Demo video

[`video/demo.mp4`](video/demo.mp4) (3:09): calendar route with the tool, conversation memory follow-up,
regulations route with the rewrite-and-retry loop, out-of-scope refusal and a multi-part question, plus the E3 results.

## Notebook

**[`notebooks/01_first_review.ipynb`](notebooks/01_first_review.ipynb)**: project first review (Day 01 milestone:
*environment and model running; prompts, chains and tools working in isolation*). It is saved **with all outputs**,
so it can be read directly on GitHub without running anything.

| Section | Requirement | What it shows |
|---|---|---|
| 0 | Environment | Ollama models, inference parameters per node, model smoke test, Chroma with 703 chunks |
| 1 | R1 Prompt templates | the 11 `ChatPromptTemplate`s and one rendered with its variables |
| 2 | R2 Few-shot / CoT (+ R9) | few-shot router (9 examples) on one question per route; CoT router with its steps; Pydantic output |
| 3 | R3 Sequential chains | condense chain (follow-up → standalone question) and RAG answer chain with sources |
| 4 | R8 Tool use | `search_calendar` called directly, then chosen by the model with `bind_tools` |
| 5 | R4 Parallel chain | decomposer → `RunnableParallel` (regulations + calendar) → synthesizer |

To run it again (about 6 min on CPU): open it in VS Code or Jupyter from the `notebooks/` folder with the project's
Python environment, with Ollama running and the vector store built (`python -m src.ingest`). It does not run on
Google Colab as is, because the models are served by a local Ollama instance.

## Architecture

```
START → contextualize (memory) → router ─┬─ regulations → retrieve → check_retrieval ─ ok ──→ generate → END
                                          │                  ↑              ├─ low & retries<1 → rewrite_query ┐
                                          │                  └──────────────┼──────────────────────────────────┘ (loop)
                                          │                                 └─ low & retries=1 → handoff → END
                                          ├─ calendar ──→ calendar_tool (LLM calls search_calendar) → END / handoff
                                          ├─ multi_part → decompose → RunnableParallel(2 branches) → synthesize → END
                                          └─ out_of_scope → fixed polite refusal → END
```

| Req | Where |
|---|---|
| R1 Prompt templates | `src/prompts.py` (11 `ChatPromptTemplate`s, system role + variables + output format) |
| R2 Few-shot / CoT | `ROUTER_FEW_SHOT` (9 examples), `ROUTER_COT` (step-by-step) |
| R3 Sequential chain | `src/chains.py` – e.g. `CONDENSE_PROMPT | llm | StrOutputParser | strip` |
| R4 Parallel chain | `build_parallel_answer_chain` – `RunnableParallel(answer_a, answer_b)` → synthesizer |
| R5 Router | conditional edge after `router` with 4 routes |
| R6 Memory | `MemorySaver` checkpointer per `thread_id` + `contextualize` node; Chroma vector store |
| R7 LangGraph | `src/graph.py` – typed `AgentState`, 10 nodes, 3 conditional edges, rewrite→retrieve loop |
| R8 Tool use | `src/tools.py` – `search_calendar` bound with `bind_tools`, computes days left |
| R9 Structured output | Pydantic `RouteDecision`, `RetrievalGrade`, `Decomposition` (Ollama JSON schema) |
| R10 Open LLM | Qwen2.5 3B (router + generation), EmbeddingGemma; Gemma 3 1B as E2 baseline |
| R11 Parameters | `src/config.py` – `PRESETS` + `NODE_PARAMS` per node |
| R12 Advanced | RAG over 7 official regulations (211 pages, 703 chunks) with a check-and-retry loop |
| R13 UI | `src/streamlit_app.py` |

## Data

All data is public, downloaded from yachaytech.edu.ec (`data/raw/`): Estatuto UITEY, regulations on
enrollment and fees, scholarships, admission and leveling, residences, curricular integration work,
the national CES Reglamento de Régimen Académico (2023), and the 2026 academic calendars (transcribed by hand to `data/calendar_2026.csv`). No personal data.

## Layout

```
src/config.py   models, paths, inference presets per node
src/prompts.py  all prompt templates + few-shot examples
src/chains.py   LCEL chains, Pydantic schemas, retriever, parallel chain
src/tools.py    calendar tool
src/graph.py    LangGraph state, nodes, edges
src/ingest.py   PDF -> chunks -> Chroma
src/app.py      CLI;  src/streamlit_app.py  web UI
notebooks/      01_first_review.ipynb: R1–R4 and R8 working in isolation (first review)
eval/           test cases and experiments E1–E3 (results in eval/results/, failures in eval/FAILURES.md)
report/         IEEE paper (main.tex, main.pdf) and slides (report/slides/)
```
