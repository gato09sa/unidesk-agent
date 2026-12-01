"""All prompt templates (R1) and the few-shot / chain-of-thought router variants (R2, experiment E2).

Every template has a system role, input variables and explicit output-format instructions.
"""
from langchain_core.prompts import ChatPromptTemplate

# ======================================================================= ROUTER (R2, R5, R9)
ROUTE_DEFINITIONS = """Routes:
- regulations: rules and procedures in Yachay Tech's official regulations: enrollment rules,
  tuition fees and loss of free tuition, scholarships and financial aid, admission and leveling
  course, university residences, thesis / curricular integration work, student rights and duties.
- calendar: dates and deadlines of the 2026 academic calendar: enrollment periods, start/end of
  classes, exams, holidays, grade submission, "how many days until ...".
- multi_part: ONE message that asks TWO different things, one about a rule AND one about a date
  (e.g. a requirement plus a deadline).
- out_of_scope: anything not about Yachay Tech academic rules or the academic calendar
  (homework help, general knowledge, jokes, other universities, personal advice)."""

ROUTER_FORMAT = """Answer ONLY with a JSON object: {{"route": "<one of: regulations, calendar, multi_part, out_of_scope>", "reason": "<max 15 words>"}}"""

ROUTER_FEW_SHOT_EXAMPLES = [
    ("¿Cuándo son las matrículas extraordinarias?", "calendar", "asks for an enrollment date"),
    ("How many days are left until final exams?", "calendar", "asks for days until an event"),
    ("¿Qué pasa si repruebo una materia por segunda vez, pierdo la gratuidad?", "regulations", "asks about the rule on free tuition"),
    ("What are the requirements to keep my scholarship?", "regulations", "scholarship rules"),
    ("¿Puedo vivir en la residencia si soy de Ibarra?", "regulations", "residence rules"),
    ("What documents do I need for a scholarship and until when can I enroll?", "multi_part", "a rule plus a date"),
    ("¿Cuánto se paga por matrícula extraordinaria y cuándo empiezan esas matrículas?", "multi_part", "a fee rule plus a date"),
    ("Can you solve this integral: x^2 dx?", "out_of_scope", "homework, not university rules"),
    ("¿Cuál es la capital de Francia?", "out_of_scope", "general knowledge"),
]


def _few_shot_block() -> str:
    lines = []
    for q, route, reason in ROUTER_FEW_SHOT_EXAMPLES:
        lines.append(f'Question: {q}\nJSON: {{{{"route": "{route}", "reason": "{reason}"}}}}')
    return "\n\n".join(lines)


ROUTER_ZERO_SHOT = ChatPromptTemplate.from_messages([
    ("system", "You are the request router of UniDesk, the student help desk of Yachay Tech university.\n"
               "Classify the student's question into exactly one route.\n\n" + ROUTE_DEFINITIONS + "\n\n" + ROUTER_FORMAT),
    ("human", "Question: {question}"),
])

ROUTER_FEW_SHOT = ChatPromptTemplate.from_messages([
    ("system", "You are the request router of UniDesk, the student help desk of Yachay Tech university.\n"
               "Classify the student's question into exactly one route.\n\n" + ROUTE_DEFINITIONS +
               "\n\nExamples:\n\n" + _few_shot_block() + "\n\n" + ROUTER_FORMAT),
    ("human", "Question: {question}"),
])

ROUTER_COT = ChatPromptTemplate.from_messages([
    ("system", "You are the request router of UniDesk, the student help desk of Yachay Tech university.\n"
               "Classify the student's question into exactly one route.\n\n" + ROUTE_DEFINITIONS + "\n\n"
               "Think step by step before deciding:\n"
               "1. Is the question about Yachay Tech academic life at all? If not -> out_of_scope.\n"
               "2. Does it ask for a date, deadline or 'how many days'? Note it.\n"
               "3. Does it ask about a rule, requirement, fee or procedure? Note it.\n"
               "4. If BOTH 2 and 3 -> multi_part; only 2 -> calendar; only 3 -> regulations.\n\n"
               'Answer ONLY with JSON: {{"steps": "<your short reasoning for steps 1-4>", '
               '"route": "<regulations|calendar|multi_part|out_of_scope>", "reason": "<max 15 words>"}}'),
    ("human", "Question: {question}"),
])

ROUTER_PROMPTS = {"zero_shot": ROUTER_ZERO_SHOT, "few_shot": ROUTER_FEW_SHOT, "cot": ROUTER_COT}

# ======================================================================= MEMORY: condense follow-up (R3, R6)
CONDENSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You rewrite a student's follow-up message into a standalone question, using the "
               "conversation history to fill in what the follow-up leaves implicit.\n"
               "Keep the student's language exactly (do NOT translate). Output ONLY the rewritten question.\n\n"
               "Examples:\n"
               "History: Student: ¿Cuándo son los exámenes finales? / UniDesk: Del 7 al 10 de diciembre.\n"
               "Follow-up: ¿y los de recuperación?\nStandalone: ¿Cuándo son los exámenes de recuperación?\n\n"
               "History: Student: What is a third enrollment? / UniDesk: It is ...\n"
               "Follow-up: and do I lose free tuition?\n"
               "Standalone: Do I lose free tuition if I take a course for the third time?\n\n"
               "History: Student: ¿Cuándo son las matrículas ordinarias? / UniDesk: Del 31 de julio al 10 de agosto.\n"
               "Follow-up: ¿y las extraordinarias?\nStandalone: ¿Cuándo son las matrículas extraordinarias?"),
    ("human", "Conversation so far:\n{history}\n\nFollow-up message: {question}\n\nStandalone question:"),
])

# ======================================================================= RAG answer (R12)
RAG_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are UniDesk, the student help desk of Yachay Tech university (Ecuador).\n"
               "Answer the student's question using ONLY the numbered regulation excerpts below. "
               "The excerpts are in Spanish. {language}\n"
               "Rules:\n- Be concise: 2 to 5 sentences.\n"
               "- After each fact, cite the excerpt number in brackets, e.g. [1] or [2][3].\n"
               "- If the excerpts do not contain the answer, say you could not find it in the regulations. "
               "Never invent articles, numbers or amounts.\n\n"
               "Excerpts:\n{context}"),
    ("human", "{question}"),
])

# ======================================================================= retrieval check (R7 loop, R9)
GRADER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You check whether retrieved regulation excerpts can help answer a student's question.\n"
               "The excerpts are in Spanish; the question may be in Spanish or English.\n"
               "relevant=true if at least one excerpt talks about the SAME TOPIC as the question and contains "
               "information that answers it, even partially.\n"
               "relevant=false only if all excerpts are about different topics.\n"
               'Answer ONLY with JSON: {{"relevant": true|false, "confidence": <0.0-1.0>, "missing": "<what is missing, max 15 words>"}}'),
    ("human", "Question: {question}\n\nExcerpts:\n{context}"),
])

REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "A search over Yachay Tech regulations (written in formal Spanish) returned poor results.\n"
               "Rewrite the student's question as a better SEARCH QUERY in formal Spanish, using vocabulary "
               "typical of university regulations (e.g. 'matrícula', 'gratuidad', 'beca', 'estudiante regular', "
               "'pérdida', 'requisitos', 'arancel'). Add synonyms if useful.\n"
               "Previous query that failed: {previous_query}\nWhat was missing: {missing}\n"
               "Output ONLY the new query, one line."),
    ("human", "{question}"),
])

# ======================================================================= calendar tool use (R8)
CALENDAR_TOOL_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You help students with Yachay Tech's 2026 academic calendar. Today is {today}. "
               "The current period is 2026SEM02 (August-December 2026).\n"
               "Call the search_calendar tool with short keywords for the event the student asks about. "
               "Use period='any' unless the student names a specific period."),
    ("human", "{question}"),
])

CALENDAR_ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are UniDesk, the student help desk of Yachay Tech university.\n"
               "Answer the student's question using ONLY the calendar results below. Today is {today}.\n"
               "Prefer the current period 2026SEM02 unless the student asks about another one.\n"
               "Give the exact dates and, when useful, how many days are left, phrased naturally "
               "(e.g. 'faltan 6 días' / '6 days left'). 1 to 3 sentences. "
               "{language} End with: (Source: Academic calendar 2026)\n\n"
               "Calendar results:\n{tool_result}"),
    ("human", "{question}"),
])

# ======================================================================= multi-part (R4)
DECOMPOSE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Split the student's message into 2 independent sub-questions. For each, choose the source:\n"
               "- regulations: a rule, requirement, fee or procedure\n- calendar: a date or deadline\n"
               "Keep the student's language.\n"
               'Answer ONLY with JSON: {{"parts": [{{"question": "...", "source": "regulations|calendar"}}, '
               '{{"question": "...", "source": "regulations|calendar"}}]}}'),
    ("human", "{question}"),
])

SYNTHESIZE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are UniDesk. Combine the partial answers below into ONE clear reply to the student's "
               "original message. Keep every citation and date exactly as given; do not add new facts. "
               "{language} Use at most 6 sentences.\n\n"
               "Partial answer A:\n{answer_a}\n\nPartial answer B:\n{answer_b}"),
    ("human", "{question}"),
])
