# Agent Instructions & Conversation Documentation Protocol

This repository maintains persistent documentation and archives for all agent interactions, study sessions, and code developments. Agents working in this repository must strictly adhere to the following protocols.

---

## 1. Directory Structure

All documentation and interaction archives must be organized under the `doc/` directory:

```text
doc/
├── notes/
│   └── <N>. <Session Title>/
│       ├── ... (detailed study notes)
│       └── ...
└── prompts/
    └── <N>. <Session Title>/
        ├── conversation.md            # Full authentic chat archive rendered from transcript_full.jsonl
        └── transcript_full.jsonl      # Exact unmodified runtime transcript log
```

- **`doc/notes/`**: Houses educational study notes, comprehensive breakdowns, code explanations, and reference materials derived from conversations.
- **`doc/prompts/`**: Houses serial session folders containing the exact verbatim transcript log (`transcript_full.jsonl`) and its full authentic chat archive Markdown rendering (`conversation.md`).

---

## 2. Folder Naming & Management Rules

### A. Serial Session Folders (`<N>. <Session Title>/`)
- For every distinct conversation session, create a dedicated folder with an incrementing major integer prefix under `doc/prompts/` (and a matching folder under `doc/notes/` when study notes are produced):
  - `doc/prompts/<N>. <Session Title>/` (e.g., `doc/prompts/4. Decision Trees and Random Forests/`)
  - `doc/notes/<N>. <Session Title>/`
- **Determining `<N>`**: Inspect `doc/prompts/` across existing `<N>. .../` folders and legacy `0N_...` folders to find the highest existing major integer prefix, and assign `N = N_max + 1` for a new conversation.

### B. Descriptive Session Titles
- Pair the serial prefix `<N>. ` with a concise descriptive title reflecting the core concepts or files discussed.
- If a session broadens meaningfully, update the session folder title (while keeping the same `<N>` prefix) and reflect the expanded scope in `conversation.md`.

### C. Chat Continuations
- If a conversation is continued, resumed, or revisited, **do not** create a new `<N+1>` folder.
- Continue updating the **existing session folder** (`doc/prompts/<N>. <Session Title>/` and matching `doc/notes/` folder).

---

## 3. Study Notes Standards (`doc/notes/`)

When writing or updating study notes:

1. **Simple, Accessible Language**:
   - Explain concepts using clear, intuitive language, analogies, and step-by-step reasoning.
   - Avoid unnecessary jargon; where technical terms are introduced, provide plain-English definitions first.

2. **Maximum Detail & Rigor**:
   - Be thorough. Do not gloss over edge cases, implementation nuances, mathematical derivations, or architecture choices.
   - Include code snippets, input/output examples, complexity analyses ($O(n)$, memory bounds), and diagrams where appropriate.

3. **Standard References & Citations**:
   - Include standard citations and authoritative references for all theory, algorithms, and libraries used.
   - Examples:
     - Textbook references (e.g., *Pattern Recognition and Machine Learning* by Christopher Bishop; *Deep Learning* by Goodfellow, Bengio, and Courville; *Hands-On Machine Learning* by Aurélien Géron).
     - Landmark research papers (author, title, arXiv/journal link).
     - Official documentation (Python, PyTorch, NumPy, Scikit-learn, etc.).

4. **Structured Note Layout**:
   - **Overview / Objective**: High-level motivation and what this topic addresses.
   - **Key Concepts & Theoretical Foundations**: Detailed explanations and formulas.
   - **Implementation Details**: Code explanations, walkthroughs, and practical considerations.
   - **Key Takeaways & Pitfalls**: Common bugs, gotchas, and performance tips.
   - **References & Further Reading**: Formal bibliography and documentation links.

---

## 4. Conversation Archives & Prompts (`doc/prompts/`)

Inside each `doc/prompts/<N>. <Session Title>/` folder, maintain:

1. **`transcript_full.jsonl`**:
   - An exact, unmodified UTF-8 copy of `<appDataDir>/brain/<conversation-id>/.system_generated/logs/transcript_full.jsonl`.
   - Never truncate, edit, or reformat lines in `transcript_full.jsonl`.
2. **`conversation.md` (Full Authentic Chat Archive)**:
   - A complete Markdown rendering that **looks exactly the same as the AI response in the chat interface, alongside the user prompts**.
   - Structured sequentially by turns (`## Turn <N>`) with:
     - `### 👤 User`: Verbatim user input and prompt context.
     - `### 🧠 AI Thinking`: Internal chain-of-thought inside `<details><summary>Click to expand internal reasoning</summary>...</details>`.
     - `### 🤖 Assistant Response`: The exact, full AI response as rendered in the chat interface (with all markdown headings, explanations, code snippets, mathematical derivations, and citations verbatim).
   - **No Synthetic Executive Summaries**: Do NOT replace or truncate the chat archive with high-level summaries (such as the legacy `summary.md` format) that omit the actual derivations, code, and explanations provided in the chat.

### Full Authentic Chat Archive Format (`conversation.md`)

```markdown
# <N>. <Session Title>

- **Conversation ID**: `<conversation-id>`
- **Date / Timestamp**: `<YYYY-MM-DDTHH:MM:SS+Offset>`
- **Model**: `<Model Name>`
- **Target File(s)**: [`<filename>`](file:///path/to/file)

---

## Turn 1

### 👤 User

<USER_REQUEST>
<Exact verbatim user prompt text, including any context tags>
</USER_REQUEST>

### 🧠 AI Thinking

<details>
<summary>Click to expand internal reasoning</summary>

<Verbatim model chain-of-thought>

</details>

### 🤖 Assistant Response

<The exact, complete AI response as rendered in the chat interface, containing all markdown headings, explanations, mathematical derivations, code blocks, and diagrams verbatim>

---

## Turn 2

### 👤 User
...

### 🧠 AI Thinking
...

### 🤖 Assistant Response
...
```
3. **Companion Plans & Walkthroughs (Optional, Fractional Suffixes)**:
   - If plans or walkthroughs are produced, store them in the same folder as `<N>.1 Implementation Plan - <Plan Title>.md` and `<N>.2 Walkthrough - <Title>.md`.

### Update Cadence (Keeping the Archive Current)
Because the runtime writes a turn's final `PLANNER_RESPONSE` (final `thinking` and `content`) to `transcript_full.jsonl` after the turn finishes:
1. **At the start of each turn (or when continuing from a prior `<conversation-id>`):**
   - Copy `<appDataDir>/brain/<conversation-id>/.system_generated/logs/transcript_full.jsonl` to `doc/prompts/<N>. <Session Title>/transcript_full.jsonl` and regenerate `conversation.md` so the previous turn's finalized `thinking` and `content` are captured verbatim (and sync the prior conversation's folder if continuing).
2. **Before sending each new final response:**
   - Re-copy `transcript_full.jsonl`, regenerate `conversation.md` to capture all completed steps of the current turn (new user prompt, tool calls, and intermediate `thinking`), and append the exact final response under `### 🤖 Assistant Response (Pre-Commit)` (noting it will be replaced verbatim from `transcript_full.jsonl` on the next sync).
