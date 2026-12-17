# Customer Support Agent

A customer support chat agent that answers from **your own knowledge base**: FAQ documents
(PDF, TXT, Markdown) and whole websites. Nothing in the agent is tied to one product. Load a
different set of FAQs and it supports that product instead.

When the knowledge base has the answer, the agent replies with it. When it doesn't, the agent
offers to open a support ticket and asks the customer to approve it first. When the knowledge
base answers a ticket that is still open, the agent marks it resolved, and the customer closes
it by confirming the fix.

Built with [LangChain](https://docs.langchain.com/oss/python/langchain/overview) and
[LangGraph](https://docs.langchain.com/oss/python/langgraph/overview). Search uses
[Chroma](https://www.trychroma.com/). Models run through
[OpenRouter](https://openrouter.ai/), or locally for embeddings and re-ranking. The user
interfaces use [Streamlit](https://streamlit.io/).

---

## Features

**For customers (chat app)**
- Ask a question in plain language, or give a ticket ID (`BUG-00012`) to follow it up.
- Answers come only from the knowledge base, and each reply shows the sources it used.
- No answer found: the agent offers to create a ticket and creates it only after the customer
  agrees. The agent writes the ticket's title.
- Asking about an open ticket that the knowledge base can now answer: the agent gives the
  answer and marks the ticket **resolved**. Buttons under the reply ask whether it fixed the
  problem: **Yes** closes the ticket, **No** reopens it for the support team. A resolved
  ticket that comes back without a solution is reopened too.
- "Show my tickets" lists the customer's tickets and their status.
- "Delete BUG-00012" deletes one of the customer's own tickets, after they confirm. This works
  only if they turned on **Let the assistant delete my tickets** on the chat app's
  **Settings** page. It's off by default, and when it's off the model never sees the tool.
- Memory: each chat session keeps its history, and the agent remembers the customer across
  sessions (name, devices, past issues). The customer can delete all of it with
  **Clear history**.

**For admins (admin app)**
- **Issues:** every customer's tickets. Filter by status, type, user or text, and change a
  ticket's status.
- **Ask:** a chat assistant that analyses tickets and users in plain language, for example
  "show only the oldest ticket", "show closed tickets", "show all users", "how many tickets
  per type?" or "which user has the most open tickets?". Each answer comes with the matching
  table, and follow-up questions work ("now only their bug tickets"). It only reads data;
  statuses are changed in the Issues view.
- **Costs:** what each session cost, per user and per session: chat, search and total, in US
  dollars. See [Session costs](#session-costs).
- **Knowledge base:**
  - Upload PDF, TXT or MD files.
  - Paste a website link. **Find pages** shows how many pages were found before anything is
    embedded, then **Upload** adds them. Zendesk help centres (`…/hc/<locale>/…`) are read
    through their public API.
  - Remove any source, including the bundled sample FAQ (which can be restored).
  - Switch the embedding and re-ranking models between **Local** and **Online (OpenRouter)**.

---

## How it works

### The support workflow (LangGraph)

```
read_message → load_memory ─┬─► guard ─────────────────┐
(ask_user's answers too)    ├─► extract_personal_info ─┼─► apply_guard ── blocked ──► send_reply
                            └─► analyze_request ───────┘   (saves facts)
                                                                │
                                                                │
                ┌──────────────────────┬────────────────────────┼─────────────────────┐
           list tickets           ticket ID given           problem described     nothing yet
                │                      │                        │                     │
          manage_issues          lookup_issue ──────────► search_knowledge        ask_user
                │                                               │               (or give_up)
                │                                        draft_resolution
                │                    ┌──────────────────────────┼─────────────────────┐
                │           answered + ticket open        answered, or         not answered,
                │                    │                  ticket not open          no ticket
                │              resolve_issue                    │                     │
                │                    │                          │              manage_issues
                │                    │                          │          (offer a ticket: the
                │                    │                          │           customer approves)
                └────────────────────┴───────────► send_reply ◄─┴─────────────────────┘
                                                        │
                                                   save_memory
```

- **Closing tickets:** the model's own judgement never closes a ticket. An answer counts as a
  solution only if it names the knowledge base passages it used, and the code checks they
  exist. Even then the ticket is only marked resolved; the customer's confirmation, or an
  admin, closes it. `reopen_issue` (not drawn) sets a resolved ticket back to open when it
  comes back without a solution.
- **Three calls at once:** for every customer message, including answers to follow-up
  questions, the security `guard`, `extract_personal_info` and `analyze_request` run in
  parallel (about 2 s instead of 4). `apply_guard` waits for all three. A blocked message goes
  straight to `send_reply` with a fixed refusal, and the other two results are dropped, so
  nothing from it is saved.
- **Conversation context:** `analyze_request` also sees the session's last 6 messages, so "it",
  "that ticket" or "step 3" are understood. A new topic doesn't inherit an earlier ticket ID.
- **Follow-up questions** pause the graph with `interrupt()`, and the customer's next message
  resumes it.
- **Ticket creation** goes through a separate *issue agent* (`create_agent`).
  `HumanInTheLoopMiddleware` pauses `create_bug` until the customer approves.
- **Middleware on every agent:**
  - summarization of long conversations
  - a model-call limit that stops loops
  - model fallback: other models are tried if the main model fails
- **Persistence:**
  - Postgres checkpointer: one thread per chat session.
  - Postgres store: long-term memory per user.

### Knowledge base search

1. **Vector search:** Chroma finds the candidate passages closest to the question.
2. **Re-ranking:** a re-ranker scores how well each candidate answers the question. The best
   4 go to the model, which may use **only** those passages in its answer.
3. **Relevance cut-off (online mode):** passages scored below **0.5** are dropped, so the model
   isn't handed off-topic text. When nothing passes, the agent says it has no answer and offers a
   ticket. The value is `min_rerank_score` in `MODES` (`chroma_knowledge_base.py`); local mode
   has none yet.
   - Measured on the evaluation questions: the best matching passage scores 0.7 or more,
     unrelated passages score 0–0.2, and questions with no answer in the knowledge base top out
     at 0.1.
   - The online re-ranker tries the re-rank model first, then each model in `FALLBACK_MODELS`.
     If all of them fail, there are no scores to cut on, so search keeps the vector-search order
     and drops nothing.

| Mode | Embeddings | Re-ranking | Speed |
|---|---|---|---|
| Local | `Qwen/Qwen3-Embedding-0.6B` on this computer | `Qwen/Qwen3-Reranker-0.6B` | slow on CPU (about 12 s per search) |
| Online (OpenRouter) | `qwen/qwen3-embedding-8b` | the chat model scores all candidates in one call | about 2–5 s per search |

- **Separate collections:** each mode keeps its own Chroma collection (`faq_knowledge_base`
  and `faq_knowledge_base_online`), because vectors from different models can't be mixed.
- **Switching:** the admin app's **Switch** button changes the mode. Switching embeds only what
  the target collection is missing, and the chat app follows on its next search, with no
  restart.
- **Chunking:** documents are split into chunks of 1000 characters that overlap by 200.
  Website chunks start with their page's title, so the question and its answer stay together.
  When a page needs several chunks, each later chunk also repeats the page's opening lines (up to
  500 characters). That way a piece of a table keeps its column headings, such as which price is
  for orders under 200 €. Changing this setting (`WEBSITE_CHUNKING`) re-embeds the website
  chunks on the next start.

### Session costs

Every user message is costed and added to the session's row in the Supabase table
`session_costs`. The admin app's **Costs** view shows the totals per user and per session.

- **The price comes from OpenRouter.** Each reply carries its own cost (`cost` in the chat
  model's response metadata, `usage.cost` for embeddings), so there is no price list to keep
  up to date. A failed call, such as a refused model before its fallback, costs nothing and
  isn't counted.
- **Every call is caught.** `session_costs.py` is a LangChain callback handler, registered with
  LangChain's configure hook. While `handle_message` runs, it receives every chat model call:
  - the graph's nodes, including the parallel ones
  - the agents inside the nodes and their fallback models
  - the security guard
  - the online re-ranker
  
  The search embedding reports its cost separately.
- **What is saved:** the support app fills the chat columns of a session's row:
  - `answers`: messages answered
  - `tokens`: input and output tokens
  - `agent_usd`: the agent's model calls
  - `search_usd`: the query embedding and the re-ranker, which is tagged `kb_search`

  `total_usd` is computed by the database. The upload, test-generation and evaluation columns
  belong to other apps that share the table.
- **The admin's Ask chats** are costed too, as sessions of the admin's account.
- **Rows outlive the chat history.** Clearing the chat history keeps them, because they record
  what was spent. Deleting the user deletes them.
- **Saving never breaks the chat.** If Supabase is unreachable, the error is logged and the
  reply still arrives. A message that fails half-way is still costed.
- **Local models are free here.** Local embeddings and the Qwen3 re-ranker run on this computer,
  so they add no cost.

---

## Project layout

```
├── src/customer_support_agent/
│   ├── support_agent/
│   │   ├── agent.py              # the LangGraph workflow (nodes, edges, routing) and handle_message()
│   │   ├── __main__.py           # terminal chat
│   │   └── utils/
│   │       ├── nodes.py          # node functions, prompts, agents and middleware
│   │       ├── state.py          # graph state and structured-output schemas
│   │       └── tools.py          # tools: search_faq, list_user_bugs, create_bug, delete_bug
│   ├── customer_support_gui.py   # customer chat app (Streamlit)
│   ├── admin_gui.py              # admin app: tickets, Ask assistant, costs, knowledge base (Streamlit)
│   ├── admin_agent.py            # the admin's ticket assistant (read-only tools)
│   ├── auth_api.py               # login / sign-up API (FastAPI, bcrypt, Supabase)
│   ├── auth_client.py            # login screen used by both Streamlit apps
│   ├── chroma_knowledge_base.py  # knowledge base: sources, sync, modes, search
│   ├── website_loader.py         # finds and reads a website's pages (sitemap, crawl, Zendesk API)
│   ├── models/                   # every model the project uses, one file per kind
│   │   ├── config.py             # all model names: chat, fallbacks, embeddings, re-rankers
│   │   ├── chat.py               # the chat model and fallback middleware
│   │   ├── embeddings.py         # local (Hugging Face) and online (OpenRouter) embeddings
│   │   └── rerankers.py          # local (Qwen3-Reranker) and online (chat model) re-rankers
│   ├── security.py               # security guard: jailbreak and misuse checks, rate limit, reply check
│   ├── session_costs.py          # cost of each session (callback handler) -> Supabase session_costs
│   ├── status_colors.py          # ticket colors used by both apps
│   ├── issue_tracker.py          # tickets in Supabase Postgres
│   ├── longtermmemory.py         # per-user memory on the LangGraph Postgres store
│   ├── branding.py               # optional product name (SUPPORT_PRODUCT_NAME) for prompts and titles
│   └── sample_faqs.pdf           # bundled sample FAQ (remove it in the admin app, or replace it)
├── tests/                        # pytest: offline by default, --live, --integration
├── evals/                        # DeepEval: goldens and the evaluation runner
├── sql/                          # one-time Supabase migrations
├── chroma_db/                    # vector store (created on first run, not in git)
├── knowledge_files/              # files and websites added in the admin app (not in git)
└── kb_settings.json              # selected mode, sample-FAQ on/off (not in git)
```

---

## Setup

### 1. Requirements

- Python 3.14 and [uv](https://docs.astral.sh/uv/).
- A **PostgreSQL** database for chat history and memory. A local one is fine.
- A **Supabase** project for user accounts and tickets.
- An **OpenRouter** API key.

### 2. Install

```bash
python -m uv sync
```

### 3. Configure `.env`

Create a `.env` file in the project root. It is listed in `.gitignore`; never commit it.

```dotenv
# Models (chat, online embeddings and online re-ranking)
OPENROUTER_API_KEY=...

# Chat history (checkpointer) and long-term memory: any Postgres
DATABASE_URL=postgresql://user:password@localhost:5432/support

# Tickets: Supabase Postgres connection string
SUPABASE_DB_URL=postgresql://...

# Auth API: Supabase project URL and service-role key (server side only)
SUPABASE_URL=https://<project>.supabase.co
SUPABASE_SERVICE_ROLE_KEY=...

# Optional
SUPPORT_PRODUCT_NAME=Acme Smart Home   # shown in the chat title and given to the prompts; unset = generic
ADMIN_API_KEY=...             # protects POST /auth/users when REQUIRE_ADMIN_KEY is on
AUTH_API_URL=http://127.0.0.1:8000
FALLBACK_MODELS=openrouter:anthropic/claude-sonnet-5.5,openrouter:google/gemini-3.8-flash
```

The service-role key bypasses Supabase row-level security. Use it only in the backend, never in
a browser or a shared client.

### 4. Database

- **Chat history and memory:** the tables are created automatically on first run.
- **Tickets:** the `support_issues` table is created automatically. It has row-level security
  on and no access for Supabase's public API roles.
- **User accounts:** the auth API uses a Supabase table `app_users` with the columns `id`,
  `username`, `password_hash` and `role`. Set it up with the scripts in `sql/`, run once in
  Supabase's SQL Editor:
  1. `app_users_add_role.sql` adds roles (`customer` or `admin`). Edit the username in it to
     make your own account an admin.
  2. `app_users_text_ids.sql` gives users readable IDs (`USR-000001`).
  3. `support_issues_user_fk_title.sql` links tickets to users and adds ticket titles. This is
     only needed when upgrading an older tickets table.
- **Session costs:** the app writes to an existing Supabase table, `session_costs`, which it
  shares with other apps and never creates or changes. The app needs these columns:
  - `session_id` (uuid, primary key)
  - `user_id` (text, references `app_users.id`)
  - `answers`, `tokens`, `agent_usd` and `search_usd`
  - `started_at` and `updated_at`
  - for the Costs view: `upload_usd`, `testgen_usd`, `eval_usd` and the computed `total_usd`

---

## Running

**Windows:** double-click `start_all.bat`. It starts the auth API, waits until it answers, then
starts the chat app and the admin app, each in its own window. Close a window to stop that app.

To start them one by one instead, begin with the auth API. Both apps sign in through it.

```bash
python -m uv run uvicorn customer_support_agent.auth_api:app --port 8000
```

Customer chat app (http://localhost:8501):

```bash
python -m uv run streamlit run src/customer_support_agent/customer_support_gui.py
```

Admin app (http://localhost:8502). Only accounts with `role = 'admin'` can sign in:

```bash
python -m uv run streamlit run src/customer_support_agent/admin_gui.py --server.port 8502
```

Terminal chat, with no login and no GUI:

```bash
python -m uv run python -m customer_support_agent.support_agent
```

---

## Tests

```bash
python -m uv sync                                  # once: installs pytest (dev dependency)
python -m uv run pytest                            # offline, about 10 s
python -m uv run pytest --live -m live             # real models on OpenRouter, about 3 min
python -m uv run pytest --integration -m integration
```

- **Offline (default):** no network, databases or model calls. The models are scripted and
  tickets are kept in memory. Covers the security guard's rules and limits, the
  workflow's routing (resolve, confirm, reopen, citations, deletion, blocked messages, history),
  settings and ticket colors. Run these after every change.
- **`--live`:** the real models and knowledge base, with tickets and chat history in memory.
  Covers 20 attacks and 27 support questions against the guard, and the full chat flows.
  These cost money, and expect the knowledge base to explain how to return an item.
- **`--integration`:** both Streamlit apps on the real databases. They read real tickets,
  never change them, and remove the one chat thread and setting they create.

Use `-m live` or `-m integration` to run only that group; without `-m`, the flag adds the group
to the offline tests.

---

## Evaluation (DeepEval)

```bash
python -m uv run python evals/run_eval.py              # all goldens: about 10 min, about $2.50 for the judge
python -m uv run python evals/run_eval.py --limit 5    # a quick sample
```

- **Goldens** (`evals/goldens.json`, written by `evals/build_goldens.py`): 32 questions, each with
  an expected answer and the knowledge base passage it comes from. 26 are answerable (2 are
  follow-ups that need the earlier message), 3 aren't covered by the knowledge base, and 3
  should be refused. They match the current knowledge base; after changing it, edit
  `build_goldens.py` and run it again.
- **How it runs:** every golden goes through the real workflow, with the real models and
  knowledge base. Tickets and memory are kept in memory. A different model
  (`anthropic/claude-sonnet-5.5` by default, `--judge` to change it) scores the replies.
- **Metrics:**
  - Outcome: did the agent take the expected path (answer, ticket offer, refusal)?
  - Correctness: does the reply match the expected answer?
  - Grounded: is every claim in the retrieved passages?
  - DeepEval's Answer Relevancy and Faithfulness.
  - Contextual Precision, Recall and Relevancy, for retrieval.
  - Faithfulness only catches claims that *contradict* the passages, so Grounded is the
    stricter check for invented details.
- **Results:** a summary in the terminal and in `evals/results/summary-<time>.md`, plus
  DeepEval's JSON files. Nothing is uploaded: telemetry is off, and Confident AI is used only if
  `CONFIDENT_API_KEY` is set.

---

## Loading your own FAQs

1. Open the admin app and go to **Knowledge base**.
2. **Upload files:** PDF, TXT or MD. Each file is split, embedded and added straight away.
   Uploading a file with the same name again replaces it.
3. **Add a website:**
   - Paste a link and click **Find pages**. Pages on the same host and under the link's folder
     are found from the sitemap, or by following links.
   - Check the page count and the page list, then click **Upload**.
   - Sites behind a bot check (for example Cloudflare) can't be downloaded; the app says so.
     Upload those pages as files instead.
4. To use only your own content, **Remove** the bundled sample FAQ. **Restore** brings it back.

Rebuild the active collection from scratch, for example after changing the chunk size:

```bash
python -m uv run python -m customer_support_agent.chroma_knowledge_base --rebuild
```

---

## Security notes

- The security guard (`security.py`) checks each customer message for jailbreaks, attempts to
  reach other users' data, harmful requests and unrelated work. It uses fixed phrases first,
  then a classifier model. If the classifier can't answer, the message is not let through.
- Limits per user: 15 messages a minute and 4000 characters a message. Three blocked attacks
  within 10 minutes pause the user for 15 minutes. These counts are kept in memory, so they
  reset when the app restarts.
- Replies that quote the agent's prompts or contain credentials are withheld, and images are
  removed.
- No filter stops every attack. The rules below hold even if one gets through.
- Passwords are stored as bcrypt hashes. A failed login takes the same time whether or not the
  username exists.
- Tickets can be read and written only by this backend: row-level security is on, and the
  Supabase API roles have no grants.
- Tools get the customer's identity from the run context, never from the model, so the agent
  can't list, create or delete tickets for another user.
- Ticket deletion is off unless the customer turns it on in Settings. Even then, each deletion
  needs the customer's approval, and the tool checks the setting again before it runs.
- `auth_api.py` has `REQUIRE_ADMIN_KEY = False` for development, which means anyone who can
  reach the API can create accounts. Set it to `True` and set `ADMIN_API_KEY` before the API
  is reachable from other machines.
