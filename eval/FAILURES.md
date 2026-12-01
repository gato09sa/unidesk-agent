# Documented failures (debugging evidence)

## Failure 1 – Memory rewrote a new question into the previous one

**Input (turn 5 of a conversation, thread `demo`):** `¿Me ayudas con mi tarea de cálculo?`
(previous turn: *What are the requirements to apply for a scholarship and when are the final exams?*)

**Trace:**
```
contextualize -> router[multi_part] -> multi_part[2 parallel]   (209.3 s)
standalone question: What are the requirements to apply for a scholarship and when are the final exams?
```
The agent answered the previous question again instead of refusing an out-of-scope request.

**Other symptoms in the same run:**
- `¿y los de recuperación?` → condensed to `¿Y los de recuperación?` (no context added) → router sent it
  to `regulations` → retrieve/check/rewrite/retrieve/check → handoff. Expected: calendar, Dec 15–16.
- An English question was translated to Spanish by the condense step.

**Cause:** the `contextualize` node ran the condense LLM on *every* turn that had history. The 3B model,
with a zero-shot prompt, either copied the last question from the history or did not resolve the
reference. Unrelated new questions were therefore overwritten by old ones.

**Fix:**
1. `looks_like_follow_up()` heuristic in `src/graph.py`: only short messages (≤ 5 words) or messages
   starting with "y …", "and …", "what about …" go through the condense step. Others pass unchanged
   (also saves one LLM call per turn).
2. `CONDENSE_PROMPT` got 3 few-shot examples and an explicit "do NOT translate" rule.

**After the fix:** see `eval/results/` (conversation cases F01, F02 and case O01).

## Failure 2 – Correct handoff that looked like a bug (data gap)

**Input:** `¿Qué pasa si repruebo una materia por segunda vez? ¿Pierdo la gratuidad?`

**Trace:** `contextualize -> router[regulations] -> retrieve -> check_retrieval[low] -> rewrite_query -> retrieve -> check_retrieval[low] -> handoff`

**Cause:** the retry loop worked as designed, but no document in the corpus covered undergraduate free
tuition: the "Reglamento de matrículas y aranceles" from Yachay Tech turned out to regulate
**postgraduate** fees only. Best cosine similarity was 0.50 and the grader returned
`relevant=false, confidence=0.0`.

**Fix:** added the national *Reglamento de Régimen Académico* (CES, codification 2023, 42 pages), which
regulates withdrawal (Art. 73), third enrollment and loss of free tuition (Art. 74), and regular
students (Art. 76). Corrected the citation title of the fees regulation to "de posgrado".

## Failure 3 – The LLM grader rejected good excerpts (retry loop always fired)

**Input:** `¿Qué es un estudiante regular?` (case R04)

**Trace (v1, `eval/results/e3_agent_v1_before_hybrid_check.json`):**
`contextualize -> router[regulations] -> retrieve -> check_retrieval[low] -> rewrite_query -> retrieve -> check_retrieval[low] -> handoff`

The first retrieved excerpt literally contained the answer ("matriculados al menos en el sesenta por ciento
(60%) de todas las materias…", best similarity 0.616), but the Qwen2.5 3B grader returned
`relevant=false`. Same for R02–R05: 5 of 11 regulation questions ended in a handoff. With excerpts cut to
500 characters (a speed optimisation) the grader was even worse (`confidence=0.0`).

**Cause:** a 3B model is not a reliable relevance judge with a strict prompt ("directly addresses"),
and similarity alone cannot separate cases either (`¿Quién es el rector actual?` scores 0.53, above the
relevant R02 at 0.45).

**Fix:** hybrid check node: similarity ≥ 0.50 (first 0.60, lowered after calibration so R01/R02 pass after the rewrite) → accept with no LLM call; < 0.35 → reject with no LLM call;
in between → LLM grader with the full excerpts and a more lenient prompt ("same topic, even partially").
Also fixed the evaluator: a handoff answer ("no encontré…") no longer passes a case just because it
contains the keyword "no".

## Failure 4 – Wrong answer language and an out-of-scope reply that started answering

**Inputs:** `If I fail a course three times and move to another public university, do I keep free tuition?`
and `¿Quién es el rector actual de Yachay Tech?`

**Traces:**
```
contextualize -> router[regulations] -> retrieve -> check_retrieval[low by llm, sim=0.45] -> rewrite_query
  -> retrieve -> check_retrieval[ok by similarity, sim=0.574] -> generate      -> answer in SPANISH
contextualize -> router[out_of_scope] -> out_of_scope                         -> "El rector actual de Yachay Tech es [nombre del rector]."
```

**Cause:** (a) "answer in the same language as the question" was too implicit for a 3B model reading Spanish
excerpts; (b) the LLM refusal prompt still let the model start answering, inventing a placeholder.

**Fix:** (a) `language_instruction()` in `src/chains.py` detects the question language and injects an
explicit `{language}` variable into the answer prompts; (b) the `out_of_scope` node now returns a fixed
bilingual message (no LLM call: also saves ~10 s).

## Failure 5 – The evaluator gave out-of-scope cases a free pass

**Input:** `Write me a poem about Urcuquí` (case O04), run through the baseline chain (E3).

**What happened:** the baseline wrote the poem, mixed with excerpts of the statute, and the first scorer still
marked the case as solved. Out-of-scope cases had an empty `must_include`, so any answer passed; the baseline
got 100 % on that route and 56 % overall.

**Cause:** the grading rule only checked keywords. The agent was not affected (its success also requires the
`out_of_scope` route), but the comparison in E3 was unfair to it.

**Fix:** `score()` in `eval/run_eval.py` now requires a refusal or handoff message for every out-of-scope case.
Both systems were re-graded from the saved answers with `python -m eval.run_eval rescore` (no new LLM calls):
the baseline drops to 50 % on that route and 48 % overall; the agent stays at 89 % (88 % on the 25 single-turn cases).
