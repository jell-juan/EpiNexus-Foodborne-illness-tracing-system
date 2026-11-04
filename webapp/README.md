# EpiNexus web app

Flask service plus browser UI around `GNNModel` (the trained HAN in `gnn_model.py`).

## Run (macOS Terminal)

```bash
cd ~/EpiNexus-Foodborne-illness-tracing-system
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r webapp/requirements.txt
python webapp/app.py
```

Open http://127.0.0.1:5050. If there is no checkpoint yet, train first: `python gnn_model.py --epochs 30 --patience 6`.

Bill image upload is optional. Set `SARVAM_API_KEY` in the repository root `.env` file to enable JPEG and PNG receipt extraction with Sarvam Vision; text-only chat works without it.

The first screen is **sign in**. Pick **Customer** or **Admin**, then sign in or create an account.

- **Accounts:** one per Gmail address. People create a separate EpiNexus password (min 8 characters), stored hashed with scrypt in `webapp/users.json`. Never use your real Gmail password here.
- **Admin accounts** need the access code (default `PCCOE-2026`, change with `EPINEXUS_ADMIN_CODE`). An admin can also sign in as a customer.
- **Customer** → the chatbot. It asks for the restaurant, location or dish when missing, then sends the complaint JSON (with `reported_by`) to `GNNModel.predict()`.
- **Admin** → Overview (most likely source + combined normalised map), Graph (tap a node for info), Complaints (last 24 h), Edges (add invoice-verified edges).

### Real "Sign in with Google" (optional)

1. In Google Cloud Console → APIs & Services → Credentials, create an **OAuth client ID** (type: Web application).
2. Add `http://127.0.0.1:5050` and `http://localhost:5050` under **Authorized JavaScript origins**.
3. Start the app with the ID: `GOOGLE_CLIENT_ID=xxxx.apps.googleusercontent.com python webapp/app.py`

A "Continue with Google" button then appears on the sign-in page. The server verifies Google's ID token before signing anyone in; it never sees the Google password.

To open it on your phone, run `HOST=0.0.0.0 python webapp/app.py` and visit `http://<your-mac-ip>:5050` on the same Wi-Fi.


## Chat LLM (Qwen2.5, runs locally)

The customer chatbot is run by a small local LLM, not rules. Each turn Qwen2.5-Instruct reads the conversation and returns schema-constrained JSON (`reply`, `complaint`, `complete`). `llm_chat.py` then checks that output before it reaches the GNN:

- restaurants are resolved against the FSSAI registry with `nlp_complaint.RegistryIndex` (gives `registration_id` and tier),
- dish, restaurant and location must appear in the user's own words, so the model can't invent them,
- symptoms are limited to the canonical list; severity is clamped to 1-10; `consumed_at` must be a recent ISO time.

**Install once (Mac, venv active):**

```bash
bash webapp/setup_llm.sh          # Qwen2.5-3B (~2 GB), as in the deck
bash webapp/setup_llm.sh 1.5b     # smaller and faster (~1 GB)
```

**Or use Ollama** (no compiling): install from ollama.com, run `ollama pull qwen2.5:3b`, then start the app with
`EPINEXUS_LLM_BACKEND=ollama python webapp/app.py`.

The dot next to your name in the header is green only when both the GNN checkpoint and the chat LLM are loaded; hover it for details. If the LLM isn't available, the chat shows a yellow banner explaining why.

| Variable | Default |
|---|---|
| `EPINEXUS_LLM_BACKEND` | `llama_cpp` (or `ollama`) |
| `EPINEXUS_LLM_MODEL` | `models/qwen2.5-3b-instruct-q4_k_m.gguf` |
| `EPINEXUS_OLLAMA_MODEL` | `qwen2.5:3b` |

## Files

| File | Role |
|---|---|
| `auth.py` | Accounts: Gmail + hashed EpiNexus password, role chosen at sign-in, optional Google sign-in |
| `app.py` | Flask routes wrapping `GNNModel` (predict, combined map, most likely source, 24 h complaints, verified edges) |
| `llm_chat.py` | LLM chatbot: Qwen2.5 via llama-cpp-python or Ollama, registry grounding, GNN-ready complaint JSON |
| `setup_llm.sh` | Installs llama-cpp-python (Metal) and downloads the Qwen GGUF |
| `nlp.py` | Old rule-based extractor, no longer used (safe to delete) |
| `templates/index.html`, `static/` | The UI |

Data files are written in the repo root: `complaint_probability_maps.json` (24 h tracker) and `verified_edges.json`.

## API

| Method | Path | Notes |
|---|---|---|
| POST | `/api/chat` | `{message}` → `asking` (LLM's next question) or `filed` (complaint + GNN top sources) |
| POST | `/api/chat/reset` | start a new complaint |
| GET | `/api/llm/status` | chat model status |
| POST | `/api/auth/register` | `{email, password, name, role, admin_code?}` |
| POST | `/api/auth/login` | `{email, password, role}` |
| POST | `/api/auth/google` | `{credential, role, admin_code?}` (only when GOOGLE_CLIENT_ID is set) |
| GET | `/api/auth/me` · POST `/api/auth/logout` | current user / sign out |
| GET | `/api/admin/overview` | combined map, most likely source, 24 h count |
| GET | `/api/admin/graph` | nodes with combined probability and violation flag, edges with priors |
| GET | `/api/admin/node/<id>` | node info, inspection record, edges, complaints involving it |
| GET | `/api/admin/complaints` | last 24 h, newest first |
| POST | `/api/admin/edges` | `{source_id, supplier_id, invoice_id, supplier_licence}` |

Settings via environment variables: `PORT`, `HOST`, `EPINEXUS_ADMIN_CODE`, `EPINEXUS_GMAIL_ONLY` (set `0` to allow any email), `GOOGLE_CLIENT_ID`, `EPINEXUS_SECRET_KEY`, `EPINEXUS_CHECKPOINT`.

`users.json` and `.secret_key` are created in `webapp/` and listed in `webapp/.gitignore`, so they won't be committed.

The NLP step is rule-based so the demo runs offline. To swap in an LLM, replace `ComplaintNLP.extract()` and keep the same return shape.
