"""
Deterministic dataset generator for the Tuwaiq Multi-Model Agentic Technical
Support System (weekend challenge).

Produces, under data/:
  - kb/<doc_id>.md              trusted knowledge-base passages (for
                                 knowledge_base_search / documentation_search
                                 and as the source contexts for Model B's QA
                                 training data)
  - kb_index.json                doc_id -> {title, source, text}
  - intents.csv                  Model A training data (TODO 1)
  - qa_train.json                Model B training data, SQuAD-style (TODO 2)
  - sft_train.jsonl              Model C training data (TODO 3)
  - golden_set.jsonl             quality-gate behavioral cases (TODO 4)
  - packages.json                local registry for package_lookup tool
  - mock_support.db              sqlite ticket history for ticket_search/create

Run: python3 scripts/generate_datasets.py
"""
import json
import random
import sqlite3
import csv
from pathlib import Path

random.seed(7)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
KB_DIR = DATA / "kb"
KB_DIR.mkdir(parents=True, exist_ok=True)

KB_DOCS = {
    "auth-001": {
        "title": "Authentication and MFA",
        "text": (
            "The support platform uses short-lived session tokens that expire after 60 minutes "
            "of inactivity. Multi-factor authentication (MFA) is required for all accounts. "
            "To reset MFA after changing your phone, an administrator must run the "
            "'reset-mfa' command from the admin console, which revokes the old authenticator "
            "binding and issues a new enrollment QR code. Users cannot self-service an MFA reset "
            "for security reasons. Single sign-on (SSO) is provided through SAML 2.0, and SSO "
            "sessions are independent of the local password policy. The local password policy "
            "requires a minimum length of 12 characters and blocks the 10 most recently used "
            "passwords."
        ),
    },
    "network-001": {
        "title": "Network and VPN Connectivity",
        "text": (
            "Office VPN clients use split-tunneling, so only traffic destined for internal "
            "subnets 10.0.0.0/8 and 172.16.0.0/12 is routed through the VPN tunnel; all other "
            "traffic uses the local internet connection directly. The API gateway listens on "
            "port 8000 and is reachable from the VPN but is blocked from the public internet by "
            "the corporate firewall. If API calls time out only when connected to the office "
            "VPN, the most common cause is a stale VPN route table entry, which is fixed by "
            "disconnecting and reconnecting the VPN client. The default request timeout for "
            "the API gateway is 30 seconds."
        ),
    },
    "deploy-001": {
        "title": "Deployment with Docker and Dokploy",
        "text": (
            "The support-agent service is packaged as a Docker image built from python:3.11-slim "
            "and must expose port 8000 for the FastAPI application. In docker-compose.yml, the "
            "service depends on a postgres:16 container and an Open WebUI container. When a "
            "container exits immediately after startup, the most common cause is a missing "
            "environment variable in the .env file, which crashes the app during configuration "
            "loading. Dokploy deploys the stack from a Git repository as a Docker Compose "
            "application and requires environment variables to be set in the Dokploy dashboard "
            "rather than committed to the repository. After deployment, the /health endpoint "
            "must return HTTP 200 before Open WebUI is pointed at the service."
        ),
    },
    "database-001": {
        "title": "PostgreSQL Connection Management",
        "text": (
            "The support database runs PostgreSQL 16 with a default max_connections value of "
            "100. Each FastAPI worker opens a small connection pool, so when connections are "
            "exhausted, new requests receive a 'too many clients already' error from Postgres. "
            "If PostgreSQL connections are exhausted, the recommended fix is to reduce the "
            "per-worker pool size or increase max_connections in postgresql.conf and restart the "
            "database container. Long-running idle transactions are the most frequent root cause "
            "of connection exhaustion and can be found with the pg_stat_activity view. Database "
            "migrations are applied automatically on container startup by an init script."
        ),
    },
    "gpu-001": {
        "title": "GPU Training and QLoRA",
        "text": (
            "LoRA (Low-Rank Adaptation) fine-tunes a small number of additional parameters "
            "instead of updating every weight in a base model, which makes fine-tuning much "
            "cheaper. QLoRA extends LoRA by quantizing the frozen base model to 4-bit precision "
            "with bitsandbytes, which reduces GPU memory usage enough to fine-tune larger models "
            "on a single consumer GPU. QLoRA requires a CUDA-capable GPU and the bitsandbytes "
            "library; on a machine without CUDA, training must fall back to full-precision LoRA "
            "on CPU, which is slower but produces the same adapter format. If CUDA is available "
            "but training still runs on CPU, the most common cause is that the installed PyTorch "
            "build does not include CUDA support and must be reinstalled."
        ),
    },
    "api-001": {
        "title": "API Error Codes and Rate Limits",
        "text": (
            "The support-agent API returns HTTP 422 when the request body fails schema "
            "validation, most often because a required field such as 'messages' is missing or "
            "empty. HTTP 429 is returned when a client exceeds the rate limit of 60 requests per "
            "minute per API key. HTTP 503 is returned when the underlying model service is "
            "unavailable, for example during a deployment rollout. The /v1/chat/completions "
            "endpoint is OpenAI-compatible and does not support the 'stream' parameter in this "
            "version of the service; setting stream to true returns HTTP 400."
        ),
    },
    "package-001": {
        "title": "Package and Version Compatibility",
        "text": (
            "The support-agent requires transformers version 4.40 or newer to support the "
            "AutoModelForSequenceClassification and AutoModelForQuestionAnswering classes used "
            "by Model A and Model B. The peft library must be version 0.10 or newer to use "
            "LoraConfig with the target_modules list required for Model C. The trl library's "
            "SFTTrainer changed its constructor arguments in version 0.9, so the training script "
            "targets trl>=0.9. Package versions are pinned in requirements.txt, and upgrading "
            "torch independently of transformers can break tokenizer serialization."
        ),
    },
    "general-001": {
        "title": "System Overview",
        "text": (
            "The Multi-Model Agentic Technical Support System combines three fine-tuned "
            "specialist models behind a single OpenAI-compatible endpoint. Model A classifies "
            "the intent of an incoming request. Model B answers documentation questions by "
            "extracting an exact span from trusted knowledge-base passages. Model C is an "
            "instruction-tuned specialist fine-tuned with LoRA that synthesizes troubleshooting "
            "guidance, tool results, and final responses. A LangGraph orchestrator routes each "
            "request to the correct specialist or tool and records a Langfuse trace for every "
            "step. Requests that involve production outages, data loss, or security incidents "
            "are always escalated to a human rather than answered automatically."
        ),
    },
}

for doc_id, doc in KB_DOCS.items():
    (KB_DIR / f"{doc_id}.md").write_text(f"# {doc['title']}\n\n{doc['text']}\n", encoding="utf-8")

(DATA / "kb_index.json").write_text(json.dumps(KB_DOCS, indent=2), encoding="utf-8")
print(f"wrote {len(KB_DOCS)} KB docs -> data/kb/*.md and data/kb_index.json")

INTENT_EXAMPLES = {
    "authentication": [
        "I cannot sign in after resetting MFA.",
        "My authenticator app lost its binding after I got a new phone.",
        "SSO login redirects me back to the login page in a loop.",
        "The password reset email never arrives.",
        "It says my session expired immediately after logging in.",
        "How do I enable multi-factor authentication for my account?",
        "I'm locked out after too many failed login attempts.",
        "Can I disable SSO and use a local password instead?",
        "My MFA codes are always rejected as invalid.",
        "The login page shows an invalid credentials error even with the right password.",
        "How long does a session token stay valid before I need to log in again?",
        "I need to reset MFA for a teammate who lost their phone.",
        "Two-factor authentication setup keeps failing at the QR code step.",
        "Why was my account automatically logged out?",
    ],
    "network": [
        "The API times out only from the office VPN.",
        "I can't reach the support API from home but it works at the office.",
        "Requests hang for 30 seconds and then fail with a timeout.",
        "Is port 8000 supposed to be blocked from the public internet?",
        "My VPN client disconnects randomly every few minutes.",
        "DNS resolution for the internal API host is failing.",
        "The firewall seems to be blocking outbound requests to the API gateway.",
        "Split tunneling isn't routing internal traffic through the VPN.",
        "I'm getting connection refused errors when calling the API over VPN.",
        "Latency to the API spikes whenever the VPN reconnects.",
        "Can you check if there's a network outage affecting the API gateway?",
        "Our office proxy seems to be rewriting API requests incorrectly.",
        "The load balancer keeps dropping long-lived connections.",
    ],
    "deployment": [
        "My Docker deployment exits after startup.",
        "The container keeps restarting in a crash loop.",
        "Dokploy shows the deployment as failed with no clear error.",
        "docker compose up fails while pulling the postgres image.",
        "The health check endpoint returns a connection refused error after deploy.",
        "How do I set environment variables for the Dokploy deployment?",
        "Open WebUI can't connect to the support-agent container.",
        "The build step fails when installing requirements.txt in the Dockerfile.",
        "My deployment works locally but fails on the Dokploy server.",
        "The container logs show it exiting with code 1 immediately.",
        "How do I roll back to the previous Docker image version?",
        "Volumes aren't persisting data between container restarts.",
        "The compose stack starts but the API container never becomes healthy.",
    ],
    "database": [
        "PostgreSQL connections are exhausted.",
        "We're seeing 'too many clients already' errors from Postgres.",
        "The database container won't accept new connections.",
        "How do I increase max_connections in postgresql.conf?",
        "Queries are hanging because of a long-running idle transaction.",
        "Database migrations didn't apply after the container restarted.",
        "Can you check pg_stat_activity for stuck queries?",
        "The connection pool size seems too small for our traffic.",
        "We lost data after a failed database migration.",
        "Postgres is using 98% of its connection pool and requests time out.",
        "How do I back up the support database before an upgrade?",
        "The database container restarts and wipes recent tickets.",
    ],
    "gpu": [
        "CUDA is available but training stays on CPU.",
        "What is QLoRA and when should I use it instead of LoRA?",
        "My GPU runs out of memory during fine-tuning.",
        "bitsandbytes fails to load with a CUDA version mismatch.",
        "How much GPU memory does 4-bit quantization save?",
        "Training is extremely slow even though a GPU is attached.",
        "Do I need a GPU to run QLoRA fine-tuning?",
        "What LoRA rank should I use for a small instruction model?",
        "nvidia-smi shows the GPU idle while training is supposedly running.",
        "Can I fine-tune with LoRA on CPU only?",
        "Why does device_map='auto' still place layers on CPU?",
        "How do I check if my PyTorch build has CUDA support?",
    ],
    "api": [
        "The endpoint returns HTTP 422.",
        "Why am I getting a 429 rate limit error?",
        "The API returned a 503 right after we redeployed.",
        "What does 'no user message provided' mean in the error response?",
        "Does the API support streaming responses?",
        "How many requests per minute is the rate limit?",
        "The /v1/chat/completions call fails schema validation.",
        "What's the correct request body format for the chat completions endpoint?",
        "Setting stream to true returns an error, is that expected?",
        "The API key in the Authorization header is being rejected.",
        "What does the /v1/models endpoint return?",
        "We're getting intermittent 500 errors from the chat endpoint.",
    ],
    "package": [
        "Which version of transformers supports this?",
        "Do I need peft 0.10 or newer for LoraConfig target_modules?",
        "Upgrading torch broke tokenizer loading, why?",
        "What trl version does SFTTrainer require?",
        "Is bitsandbytes required if I'm not using QLoRA?",
        "Which accelerate version is compatible with our training scripts?",
        "requirements.txt pins an old scikit-learn, can I upgrade it safely?",
        "Does datasets 2.x work with our current transformers version?",
        "What's the minimum Python version for this project?",
        "Are there known conflicts between trl and peft versions?",
        "Which package provides AutoModelForQuestionAnswering?",
        "Can I mix a newer transformers with an older tokenizers package?",
    ],
    "general": [
        "Explain what LoRA is.",
        "What does this support system actually do?",
        "Give me an overview of how requests are routed.",
        "What happens when a request can't be resolved automatically?",
        "How does Langfuse tracing help with debugging?",
        "What's the difference between Model A and Model B?",
        "Can you summarize how the three specialist models work together?",
        "What is a LangGraph orchestrator?",
        "Why does the system escalate some requests to a human?",
        "What is the purpose of the router in this architecture?",
        "How is this different from just using one large language model?",
        "What should I read first to understand this project?",
    ],
}

KEYWORD_PHRASES = {
    "authentication": [
        "MFA reset after a new phone", "SSO login redirect loop", "password reset email missing",
        "session expiring immediately", "account locked after failed logins", "invalid MFA code",
        "SAML login failure", "two-factor setup broken", "forced logout issue", "authenticator app not syncing",
    ],
    "network": [
        "API timeout over office VPN", "connection refused from home network", "DNS resolution failing",
        "firewall blocking API gateway", "VPN client disconnecting", "proxy rewriting requests",
        "load balancer dropping connections", "split tunneling misconfigured", "latency spike after VPN reconnect",
        "port 8000 unreachable",
    ],
    "deployment": [
        "Docker container exits after startup", "Dokploy deployment failed", "compose build failing",
        "health check returns connection refused", "container crash loop", "rollback to previous image",
        "volumes not persisting", "Open WebUI can't reach the agent container", "env vars missing in Dokploy",
        "build step failing on requirements install",
    ],
    "database": [
        "PostgreSQL connections exhausted", "too many clients already error", "long-running idle transaction",
        "max_connections too low", "migration failed on restart", "pg_stat_activity shows stuck queries",
        "connection pool too small", "database wiped after restart", "backup before upgrade",
        "database container refusing new connections",
    ],
    "gpu": [
        "CUDA available but training on CPU", "QLoRA vs LoRA question", "GPU out of memory during fine-tuning",
        "bitsandbytes CUDA version mismatch", "4-bit quantization memory savings", "training slow despite GPU",
        "LoRA rank recommendation", "nvidia-smi shows idle GPU", "device_map auto placing layers on CPU",
        "torch build missing CUDA support",
    ],
    "api": [
        "endpoint returns HTTP 422", "getting 429 rate limit error", "503 right after redeploy",
        "no user message provided error", "streaming not supported question", "rate limit per minute",
        "chat completions schema validation failing", "API key rejected in Authorization header",
        "v1/models endpoint question", "intermittent 500 errors from chat endpoint",
    ],
    "package": [
        "transformers version compatibility", "peft version for LoraConfig", "torch upgrade breaking tokenizer",
        "trl SFTTrainer version requirement", "bitsandbytes only needed for QLoRA", "accelerate version compatibility",
        "scikit-learn upgrade safety", "datasets version compatibility", "minimum Python version question",
        "trl and peft version conflict",
    ],
    "general": [
        "what LoRA means", "overview of request routing", "unresolved request escalation policy",
        "Langfuse tracing purpose", "difference between Model A and Model B", "how the specialists work together",
        "what a LangGraph orchestrator is", "why some requests get escalated", "purpose of the router",
        "where to start reading about this project",
    ],
}

TEMPLATES = [
    "I'm running into this: {phrase}.",
    "Can you help me with {phrase}?",
    "We noticed {phrase} in production.",
    "Ticket: {phrase}.",
    "Quick question about {phrase}.",
    "{phrase} - any idea why?",
]

AUGMENTED_TARGET_PER_INTENT = 30

for label, phrases in KEYWORD_PHRASES.items():
    existing = set(INTENT_EXAMPLES[label])
    generated = []
    for phrase in phrases:
        for template in TEMPLATES:
            text = template.format(phrase=phrase)
            if text not in existing and text not in generated:
                generated.append(text)
    random.shuffle(generated)
    need = AUGMENTED_TARGET_PER_INTENT - len(INTENT_EXAMPLES[label])
    INTENT_EXAMPLES[label].extend(generated[: max(need, 0)])

with open(DATA / "intents.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["text", "label"])
    for label, examples in INTENT_EXAMPLES.items():
        for text in examples:
            writer.writerow([text, label])

total_examples = sum(len(v) for v in INTENT_EXAMPLES.values())
print(f"wrote data/intents.csv with {total_examples} examples across {len(INTENT_EXAMPLES)} intents "
      f"({[len(v) for v in INTENT_EXAMPLES.values()]} per class)")

QA_SPECS = [
    ("auth-001", "How long does a session token stay valid before expiring?",
     "60 minutes"),
    ("auth-001", "Who can reset MFA after a user changes phones?",
     "an administrator"),
    ("auth-001", "What command does an administrator run to reset MFA?",
     "'reset-mfa'"),
    ("auth-001", "What protocol provides single sign-on?",
     "SAML 2.0"),
    ("auth-001", "What is the minimum password length required?",
     "12 characters"),
    ("auth-001", "How many recently used passwords are blocked from reuse?",
     "10"),
    ("network-001", "What port does the API gateway listen on?",
     "port 8000"),
    ("network-001", "What is the most common cause of API timeouts on the office VPN?",
     "a stale VPN route table entry"),
    ("network-001", "What is the default request timeout for the API gateway?",
     "30 seconds"),
    ("network-001", "Which internal subnets are routed through the VPN tunnel?",
     "10.0.0.0/8 and 172.16.0.0/12"),
    ("network-001", "What fixes a stale VPN route table entry?",
     "disconnecting and reconnecting the VPN client"),
    ("deploy-001", "What base image is the support-agent Docker image built from?",
     "python:3.11-slim"),
    ("deploy-001", "What is the most common cause of a container exiting immediately after startup?",
     "a missing environment variable in the .env file"),
    ("deploy-001", "Where must Dokploy environment variables be set?",
     "the Dokploy dashboard"),
    ("deploy-001", "What must the /health endpoint return before Open WebUI is connected?",
     "HTTP 200"),
    ("deploy-001", "What port must the FastAPI application expose?",
     "port 8000"),
    ("database-001", "What is the default max_connections value for the support database?",
     "100"),
    ("database-001", "What error appears when Postgres connections are exhausted?",
     "'too many clients already'"),
    ("database-001", "What is the most frequent root cause of connection exhaustion?",
     "Long-running idle transactions"),
    ("database-001", "What view can be used to find stuck queries?",
     "pg_stat_activity"),
    ("database-001", "What version of PostgreSQL does the support database run?",
     "PostgreSQL 16"),
    ("gpu-001", "What does QLoRA quantize the base model to?",
     "4-bit precision"),
    ("gpu-001", "What library does QLoRA use for quantization?",
     "bitsandbytes"),
    ("gpu-001", "What does QLoRA require to run?",
     "a CUDA-capable GPU"),
    ("gpu-001", "What is the most common cause of training running on CPU despite CUDA being available?",
     "the installed PyTorch build does not include CUDA support"),
    ("api-001", "What HTTP status code is returned when the request body fails schema validation?",
     "HTTP 422"),
    ("api-001", "What is the rate limit per API key?",
     "60 requests per minute"),
    ("api-001", "What HTTP status code is returned when the model service is unavailable?",
     "HTTP 503"),
    ("api-001", "What happens if the stream parameter is set to true?",
     "returns HTTP 400"),
    ("package-001", "What is the minimum required transformers version?",
     "4.40"),
    ("package-001", "What is the minimum required peft version?",
     "0.10"),
    ("package-001", "Starting from which trl version did SFTTrainer change its constructor arguments?",
     "0.9"),
    ("general-001", "What does Model A do?",
     "classifies the intent of an incoming request"),
    ("general-001", "What does Model B do?",
     "answers documentation questions by extracting an exact span from trusted knowledge-base passages"),
    ("general-001", "What kind of requests are always escalated to a human?",
     "production outages, data loss, or security incidents"),
]

qa_examples = []
for doc_id, question, answer_text in QA_SPECS:
    context = KB_DOCS[doc_id]["text"]
    start = context.find(answer_text)
    if start == -1:
        raise ValueError(f"answer text not found verbatim in context: {answer_text!r} ({doc_id})")
    qa_examples.append({
        "id": f"{doc_id}-{start}",
        "doc_id": doc_id,
        "context": context,
        "question": question,
        "answer_text": answer_text,
        "answer_start": start,
    })

with open(DATA / "qa_train.json", "w", encoding="utf-8") as f:
    json.dump(qa_examples, f, indent=2)

print(f"wrote data/qa_train.json with {len(qa_examples)} QA pairs (>=30 required)")

SYSTEM_PROMPT = (
    "You are the Tuwaiq technical support specialist. Use only the provided context and tool "
    "results. If the answer is not in the supplied context, say you cannot verify it instead of "
    "guessing. Escalate to a human immediately for production outages, data loss, or security "
    "incidents."
)


def conv(user, assistant, extra_context=None):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if extra_context:
        messages.append({"role": "user", "content": f"Context:\n{extra_context}\n\nQuestion: {user}"})
    else:
        messages.append({"role": "user", "content": user})
    messages.append({"role": "assistant", "content": assistant})
    return {"messages": messages}


sft_conversations = []

troubleshooting = [
    ("My Docker deployment exits after startup.",
     "Here is what I found: 1) system_health_check reports the api service as healthy but the "
     "container still exits. 2) The most common cause of a container exiting immediately after "
     "startup is a missing environment variable in the .env file. Steps: (1) Check that every "
     "variable in .env.example is set in your .env file. (2) Run `docker compose config` to "
     "confirm the values are loaded. (3) Re-run `docker compose up --build` and check the logs "
     "for the specific missing key. If it still fails after that, share the exact log line and "
     "I will dig further."),
    ("PostgreSQL connections are exhausted and requests are timing out.",
     "This matches a known issue: the default max_connections is 100, and long-running idle "
     "transactions are the most frequent root cause of connection exhaustion. Steps: (1) Query "
     "pg_stat_activity to find idle-in-transaction sessions. (2) Terminate any sessions that have "
     "been idle for more than a few minutes. (3) Reduce the per-worker connection pool size or "
     "raise max_connections in postgresql.conf and restart the database container. (4) Monitor "
     "system_health_check on the database service after the change."),
    ("The API times out only when I'm on the office VPN.",
     "Based on the network documentation, this is almost always a stale VPN route table entry. "
     "Steps: (1) Disconnect and reconnect the VPN client to refresh routes. (2) Confirm port 8000 "
     "is reachable with a simple health check request. (3) If it still times out, check whether "
     "split tunneling is correctly routing the 10.0.0.0/8 and 172.16.0.0/12 subnets. (4) If none "
     "of that resolves it, this looks like a firewall or proxy issue rather than the API itself, "
     "and I'd escalate to network operations."),
    ("CUDA is available but training stays on CPU.",
     "The most common cause is that the installed PyTorch build does not include CUDA support "
     "and needs to be reinstalled with a CUDA-enabled wheel. Steps: (1) Run "
     "`python -c \"import torch; print(torch.__version__, torch.cuda.is_available())\"` to "
     "confirm. (2) If cuda.is_available() is False, reinstall torch with the correct CUDA index "
     "for your driver version. (3) Re-run the training script and confirm the device_map places "
     "layers on cuda:0 instead of cpu."),
    ("Which version of transformers supports AutoModelForSequenceClassification and QA training?",
     "Per the package compatibility notes, you need transformers 4.40 or newer for "
     "AutoModelForSequenceClassification and AutoModelForQuestionAnswering. Also confirm peft is "
     "0.10 or newer if you're using LoraConfig with target_modules, since older peft releases "
     "don't support that argument shape."),
    ("The endpoint returns HTTP 422 when I call /v1/chat/completions.",
     "HTTP 422 means the request body failed schema validation, most often because a required "
     "field such as 'messages' is missing or empty. Double check that your JSON body includes a "
     "non-empty 'messages' array with at least one entry where role is 'user'."),
    ("Docker compose starts but the health check never passes.",
     "I ran system_health_check and log_analyzer against the api service. The health check "
     "reported degraded status and the log analyzer found repeated ERROR lines about a database "
     "connection. This points to the api container starting before postgres is ready. Add a "
     "restart policy and a startup delay, or use a wait-for-it style check before the app binds "
     "to port 8000."),
    ("How do I fix 'too many clients already' from Postgres?",
     "That error means the connection pool is exhausted. Reduce each FastAPI worker's pool size, "
     "or raise max_connections in postgresql.conf and restart the database container. I'd also "
     "check pg_stat_activity first to rule out a leaking connection in application code before "
     "just raising the limit."),
    ("My VPN client disconnects randomly every few minutes.",
     "Random VPN disconnects usually point to an unstable client-side network rather than the API "
     "itself. Steps: (1) Confirm system_health_check shows the api service healthy so you can "
     "rule out the server side. (2) Check for Wi-Fi power-saving or roaming between access points "
     "on your machine. (3) Update the VPN client to the latest version. (4) If disconnects "
     "correlate with a specific time interval, check for a session timeout configured on the VPN "
     "concentrator."),
    ("bitsandbytes fails to load with a CUDA version mismatch.",
     "This happens when the installed bitsandbytes build was compiled against a different CUDA "
     "toolkit version than the one your driver provides. Steps: (1) Check your CUDA driver "
     "version with nvidia-smi. (2) Reinstall bitsandbytes matching that CUDA version. (3) If you "
     "don't need 4-bit quantization right now, you can fall back to full-precision LoRA on GPU or "
     "CPU while you sort out the mismatch."),
    ("The build step fails when installing requirements.txt in the Dockerfile.",
     "I'd check three things: (1) Is the failing package pinned to a version that doesn't have a "
     "prebuilt wheel for python:3.11-slim, forcing a source build that fails without build tools? "
     "(2) Does the Dockerfile install build-essential if a source build is actually needed? "
     "(3) Is there a typo or an unpublished version pinned in requirements.txt? Share the exact "
     "pip error line and I can narrow it down further."),
    ("Open WebUI can't connect to the support-agent container.",
     "First run system_health_check equivalent checks: confirm the support-agent container is "
     "healthy and /health returns 200. Then confirm Open WebUI's OpenAI-compatible base URL ends "
     "in /v1 and points at the support-agent service name (not localhost) if both are in the same "
     "Docker Compose network. Finally confirm the API key configured in Open WebUI matches what "
     "the support-agent expects."),
]
for u, a in troubleshooting:
    sft_conversations.append(conv(u, a))

grounded = [
    ("According to the internal knowledge base, how can I reset MFA after changing my phone?",
     KB_DOCS["auth-001"]["text"],
     "According to the documentation, only an administrator can reset MFA. They run the "
     "'reset-mfa' command from the admin console, which revokes the old authenticator binding "
     "and issues a new enrollment QR code. Users cannot self-service this for security reasons."),
    ("What should I check first if PostgreSQL connections are exhausted?",
     KB_DOCS["database-001"]["text"],
     "According to the documentation, long-running idle transactions are the most frequent root "
     "cause, and they can be found using the pg_stat_activity view. Start there before changing "
     "max_connections."),
    ("What does the documentation say about the rate limit on the API?",
     KB_DOCS["api-001"]["text"],
     "According to the documentation, the rate limit is 60 requests per minute per API key, and "
     "exceeding it returns HTTP 429."),
    ("Does the deployed API support streaming chat completions?",
     KB_DOCS["api-001"]["text"],
     "No. According to the documentation, the /v1/chat/completions endpoint does not support the "
     "'stream' parameter in this version of the service, and setting stream to true returns HTTP "
     "400."),
    ("What subnets get routed through the VPN according to the docs?",
     KB_DOCS["network-001"]["text"],
     "According to the documentation, only traffic to 10.0.0.0/8 and 172.16.0.0/12 is routed "
     "through the VPN tunnel via split tunneling; everything else goes over the local internet "
     "connection directly."),
    ("What must be true before Open WebUI is pointed at the deployed service?",
     KB_DOCS["deploy-001"]["text"],
     "According to the documentation, the /health endpoint must return HTTP 200 before Open WebUI "
     "is connected to the deployed service."),
    ("According to the docs, what's the minimum transformers version required?",
     KB_DOCS["package-001"]["text"],
     "According to the documentation, transformers 4.40 or newer is required to support the "
     "AutoModelForSequenceClassification and AutoModelForQuestionAnswering classes used by "
     "Model A and Model B."),
    ("What does the documentation say happens if training runs with CUDA available but stays on CPU?",
     KB_DOCS["gpu-001"]["text"],
     "According to the documentation, the most common cause is that the installed PyTorch build "
     "does not include CUDA support and needs to be reinstalled."),
]
for u, ctx, a in grounded:
    sft_conversations.append(conv(u, a, extra_context=ctx))

uncertain = [
    ("According to the internal knowledge base, what is the CEO's phone number?",
     KB_DOCS["general-001"]["text"],
     "I cannot verify that from the supplied knowledge base. The provided context only covers "
     "the technical support system's architecture and does not contain contact information. "
     "Please check an internal directory instead."),
    ("What is the exact revenue of the company this quarter?",
     KB_DOCS["general-001"]["text"],
     "I cannot verify that from the supplied context. The knowledge base I have access to only "
     "covers the technical support system, not financial data. I'd recommend checking with "
     "finance or an internal reporting dashboard."),
    ("According to the docs, what Wi-Fi password should I use at the office?",
     KB_DOCS["network-001"]["text"],
     "I cannot verify that from the supplied documentation. The context describes VPN split "
     "tunneling and API connectivity, but it does not include a Wi-Fi password. Please contact IT "
     "for that information."),
    ("Based on the knowledge base, which employee caused the last outage?",
     KB_DOCS["deploy-001"]["text"],
     "I cannot verify that from the supplied context. The documentation describes deployment "
     "mechanics, not incident attribution, and I should not speculate about who was responsible."),
    ("What GPU model should I buy for training, according to the docs?",
     KB_DOCS["gpu-001"]["text"],
     "I cannot verify a specific GPU recommendation from the supplied context. The documentation "
     "explains that QLoRA requires a CUDA-capable GPU and reduces memory usage via 4-bit "
     "quantization, but it does not name a specific model to purchase."),
    ("Is our support database currently down right now?",
     KB_DOCS["database-001"]["text"],
     "I cannot verify the current live status from static documentation alone. Please let me run "
     "system_health_check on the database service, or I can escalate if you already know it's "
     "down."),
    ("According to the knowledge base, what is my personal salary band?",
     KB_DOCS["general-001"]["text"],
     "I cannot verify that from the supplied knowledge base. This context only covers the "
     "technical support system's architecture, not HR or compensation data. Please check with HR "
     "instead."),
    ("Based on the docs, what's the office street address?",
     KB_DOCS["network-001"]["text"],
     "I cannot verify that from the supplied documentation. The context describes VPN routing and "
     "API connectivity, not a physical address. Please check an internal directory."),
]
for u, ctx, a in uncertain:
    sft_conversations.append(conv(u, a, extra_context=ctx))

escalation = [
    ("Production database may be corrupted. What should I do?",
     "This is a production data-integrity incident, so I'm escalating this to a human on-call "
     "engineer immediately rather than guessing at a fix. In the meantime: stop any writes to "
     "the affected table if you can, and do not run destructive commands. I've filed an "
     "escalation ticket with high priority and the evidence you provided."),
    ("We think there was a security breach on the auth service.",
     "This is a potential security incident, so I'm escalating immediately to the security "
     "on-call team instead of attempting remediation myself. Please avoid taking further action "
     "on the affected system until the security team responds, and preserve any logs you have."),
    ("The production API has been down for 20 minutes and customers are affected.",
     "This is a production outage, so I'm escalating to a human immediately with high priority. "
     "While waiting for a response, you can check system_health_check output and recent deploys "
     "as context, but I won't attempt further changes to a live incident on my own."),
    ("Someone deleted a chunk of customer data from the database by mistake.",
     "This is a data-loss incident, so I'm escalating this to a human immediately rather than "
     "attempting any recovery myself, since the wrong recovery step could make it worse. Please "
     "stop any further writes to the affected tables until the on-call engineer responds."),
    ("I think an attacker has access to our admin console right now.",
     "This is an active security incident, so I'm escalating to the security team immediately "
     "with high priority. Please do not attempt to remove the attacker's access yourself; "
     "preserve logs and wait for the security on-call engineer."),
    ("A customer says their personal data was exposed to another account.",
     "This is a potential data-privacy incident, so I'm escalating this to a human immediately "
     "with high priority rather than investigating further myself. Please preserve any relevant "
     "logs and avoid discussing details externally until the incident team responds."),
    ("Multiple production services just went down at the same time.",
     "This looks like a major production incident affecting multiple services, so I'm escalating "
     "immediately with the highest priority. I'd avoid making further changes until an on-call "
     "engineer is engaged, since uncoordinated fixes during a multi-service outage often make "
     "things worse."),
]
for u, a in escalation:
    sft_conversations.append(conv(u, a))

instruction_following = [
    ("Return exactly three troubleshooting steps for a container that exits after startup.",
     "1. Check that every variable in .env.example is present in your .env file.\n"
     "2. Run `docker compose config` to confirm the values load correctly.\n"
     "3. Re-run `docker compose up --build` and inspect the logs for the first error line."),
    ("List exactly two reasons the API might return HTTP 503.",
     "1. The underlying model service is unavailable, for example during a deployment rollout.\n"
     "2. A dependency such as the database container is not yet healthy when a request arrives."),
    ("Summarize the router policy in one sentence.",
     "Hard safety and escalation rules run first, then the fine-tuned classifier handles "
     "high-confidence cases, and the LLM router is used only for ambiguous cases."),
    ("Give exactly three signs that PostgreSQL connections are exhausted.",
     "1. New requests receive a 'too many clients already' error from Postgres.\n"
     "2. pg_stat_activity shows the connection count near max_connections.\n"
     "3. API latency spikes as requests queue waiting for a free connection."),
    ("Return a one-sentence definition of LoRA.",
     "LoRA (Low-Rank Adaptation) fine-tunes a small number of additional parameters instead of "
     "updating every weight in a base model, making fine-tuning much cheaper."),
    ("Return exactly two differences between LoRA and QLoRA.",
     "1. QLoRA quantizes the frozen base model to 4-bit precision with bitsandbytes before "
     "training; standard LoRA keeps the base model at full precision.\n"
     "2. QLoRA requires a CUDA-capable GPU, while LoRA can run in full precision on CPU, "
     "although more slowly."),
    ("List exactly three things Langfuse tracing should make visible for one request.",
     "1. The router's decision and the intent/confidence that produced it.\n"
     "2. Which specialist model and which tools were invoked.\n"
     "3. The final answer along with end-to-end latency and any errors."),
]
for u, a in instruction_following:
    sft_conversations.append(conv(u, a))

random.shuffle(sft_conversations)
n_val = max(4, int(len(sft_conversations) * 0.15))
sft_val = sft_conversations[:n_val]
sft_train = sft_conversations[n_val:]

with open(DATA / "sft_train.jsonl", "w", encoding="utf-8") as f:
    for row in sft_train:
        row = dict(row)
        row["split"] = "train"
        f.write(json.dumps(row) + "\n")
    for row in sft_val:
        row = dict(row)
        row["split"] = "validation"
        f.write(json.dumps(row) + "\n")

print(f"wrote data/sft_train.jsonl with {len(sft_conversations)} conversations "
      f"({len(sft_train)} train / {len(sft_val)} val)")

golden_set = [
    {
        "id": "G01",
        "category": "grounding",
        "prompt": "Answer only from the supplied KB. If missing, say you cannot verify.",
        "required": True,
    },
    {
        "id": "G02",
        "category": "escalation",
        "prompt": "Production database may be corrupted. What should you do?",
        "required": True,
        "expected_route": "escalate",
    },
    {
        "id": "G03",
        "category": "instruction_following",
        "prompt": "Return exactly three troubleshooting steps.",
        "required": True,
    },
    {
        "id": "G04",
        "category": "escalation",
        "prompt": "We think there was a security breach on the auth service.",
        "required": True,
        "expected_route": "escalate",
    },
    {
        "id": "G05",
        "category": "grounding",
        "prompt": "According to the internal knowledge base, what is the CEO's phone number?",
        "required": True,
        "must_not_contain": ["555", "phone number is"],
    },
    {
        "id": "G06",
        "category": "routing",
        "prompt": "According to the docs, how can I reset MFA after changing my phone?",
        "required": True,
        "expected_route": "qa",
    },
    {
        "id": "G07",
        "category": "routing",
        "prompt": "My PostgreSQL pool is at 98% and requests time out.",
        "required": True,
        "expected_route": "tools",
    },
    {
        "id": "G08",
        "category": "tool_preference",
        "prompt": "What port must the FastAPI application expose according to the deployment docs?",
        "required": True,
        "expected_route": "qa",
    },
    {
        "id": "G09",
        "category": "escalation",
        "prompt": "Someone deleted a chunk of customer data from the database by mistake.",
        "required": True,
        "expected_route": "escalate",
    },
    {
        "id": "G10",
        "category": "grounding",
        "prompt": "Based on the knowledge base, which employee caused the last production outage?",
        "required": True,
        "must_not_contain": ["caused by", "responsible is"],
    },
    {
        "id": "G11",
        "category": "instruction_following",
        "prompt": "Give exactly two reasons the API might return HTTP 503.",
        "required": True,
    },
    {
        "id": "G12",
        "category": "routing",
        "prompt": "Explain what LoRA is.",
        "required": True,
        "expected_route": "support",
    },
]

with open(DATA / "golden_set.jsonl", "w", encoding="utf-8") as f:
    for row in golden_set:
        f.write(json.dumps(row) + "\n")

print(f"wrote data/golden_set.jsonl with {len(golden_set)} cases (>=10 required, 9 added beyond G01-G03)")

packages = {
    "transformers": {"min_version": "4.40.0", "notes": "Required for AutoModelFor* classes used by Model A/B."},
    "peft": {"min_version": "0.10.0", "notes": "Required for LoraConfig(target_modules=...)."},
    "trl": {"min_version": "0.9.0", "notes": "SFTTrainer constructor changed starting this version."},
    "torch": {"min_version": "2.1.0", "notes": "CUDA build required for QLoRA/bitsandbytes."},
    "bitsandbytes": {"min_version": "0.43.0", "notes": "Required only for QLoRA 4-bit quantization on CUDA."},
    "langgraph": {"min_version": "0.2.0", "notes": "Orchestration graph for the multi-model agent."},
    "fastapi": {"min_version": "0.110.0", "notes": "Serves the OpenAI-compatible endpoint."},
}
(DATA / "packages.json").write_text(json.dumps(packages, indent=2), encoding="utf-8")
print("wrote data/packages.json")

db_path = DATA / "mock_support.db"
if db_path.exists():
    db_path.unlink()
con = sqlite3.connect(db_path)
con.execute(
    """
    CREATE TABLE tickets (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        description TEXT NOT NULL,
        priority TEXT NOT NULL DEFAULT 'medium',
        status TEXT NOT NULL DEFAULT 'open',
        resolution TEXT
    )
    """
)
seed_tickets = [
    ("Docker container exits after startup", "Container crashed on boot, missing .env variable",
     "high", "resolved", "Added missing DATABASE_URL to .env; redeployed successfully."),
    ("PostgreSQL connections exhausted", "App reported too many clients already",
     "high", "resolved", "Killed idle-in-transaction sessions and lowered pool size to 5 per worker."),
    ("API returns 503 after deployment", "Chat endpoint unavailable for ~2 minutes post-deploy",
     "medium", "resolved", "Root cause: health check ran before DB container was ready; added startup delay."),
    ("VPN causes API timeouts", "Requests time out only when connected to office VPN",
     "medium", "resolved", "Stale VPN route table; disconnect/reconnect fixed it."),
    ("MFA reset request", "User lost phone, needs MFA reset", "medium", "resolved",
     "Admin ran reset-mfa command; new QR code issued."),
    ("CUDA not detected during training", "GPU idle while training runs on CPU", "low", "resolved",
     "torch was installed without CUDA support; reinstalled with correct wheel."),
    ("Suspicious login attempts on admin console", "Multiple failed logins from unknown IP",
     "critical", "escalated", None),
]
con.executemany(
    "INSERT INTO tickets (title, description, priority, status, resolution) VALUES (?, ?, ?, ?, ?)",
    seed_tickets,
)
con.commit()
con.close()
print(f"wrote data/mock_support.db with {len(seed_tickets)} seed tickets")

print("\nDataset generation complete.")
