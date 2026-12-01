# AI-usage log

Required by the project rules (section 5). Keep adding rows as you work: tool, what it produced, what we changed.

| Date | Tool | What it produced | What we changed / verified |
|---|---|---|---|
| 2026-11-24 | Claude Code (Claude Opus) | Filled the Option B proposal template (English) and a Spanish reading copy | Chose the idea, reviewed content, added team names |
| 2026-11-30 | Claude Code | Downloaded official Yachay Tech PDFs and the CES academic regulation; transcribed the 2026 calendars to `data/calendar_2026.csv` | _to do: check the CSV dates against the official PDFs_ (José / Aldrin) |
| 2026-11-30 | Claude Code | First version of `src/` (config, prompts, chains, tools, graph, ingest, CLI, Streamlit), `eval/test_cases.json`, `eval/run_eval.py`, README | _to do: read and understand every file; adjust prompts; verify gold answers in test cases_ |
| 2026-11-30 | Claude Code | Diagnosed failure #1 (condense step overwrote new questions) and #2 (fees regulation is postgraduate only); fixes in `graph.py` / `prompts.py` and new CES document | Documented in `eval/FAILURES.md` |
| 2026-12-01 | Claude Code | Diagnosed failures #3 (strict grader → hybrid similarity/LLM check), #4 (answer language, invented rector) and #5 (evaluator free pass on out-of-scope); calibrated `ACCEPT_SCORE` | Documented in `eval/FAILURES.md`; re-ran E3 |
| 2026-12-01 | Claude Code | Ran experiments E1–E3 (`eval/results/`) and the `rescore` command | Checked the tables against the JSON results |
| 2026-12-01 | Claude Code | Draft of the IEEE report (`report/main.tex`), Beamer slides and the Spanish speaker script | _to do: read and edit the text in our own words; check every number_ |
