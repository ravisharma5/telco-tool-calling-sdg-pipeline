# Telecom Tool-Calling SDG Pipeline

A synthetic data generation machenism for telecom tool-calling training. The pipeline uses the Red Hat AI Innovation Team's [`sdg_hub`](https://github.com/Red-Hat-AI-Innovation-Team/sdg_hub) `MCP Server Distillation` flow.

A teacher model explores an MCP server's tools, generates realistic NOC-style questions, executes real tool-calling trajectories against the live tools, and the results get filtered into OSFT-compatible JSONL (single-turn and multi-turn formats).

## How it fits together

```mermaid
flowchart LR
    GW["MCP Gateway\n(TMF, NWDAF, CAMARA,\ndevice-layer servers)"]
    SEED["materialize_seeds.py\nresolve tool_subset\nagainst live tools/list"]
    GEN["run-generation.py\nper-tier generation +\ntool-coverage gate"]
    LF["Langflow Agent\n(drives tool-calling)"]
    MODEL["Teacher model\n(vLLM / Gemini / any\nLiteLLM-supported API)"]
    EVAL["run-evaluation.py\ncolumn-map + OSFT\nvalidation + delivery"]
    OUT[("delivery/\nsingle-turn.jsonl\nmulti-turn.jsonl")]

    GW -->|tools/list| SEED --> GEN
    GEN <--> LF
    LF <--> MODEL
    LF -->|tool calls| GW
    GEN --> EVAL --> OUT
```

Two things worth knowing before you dive in:

- The model named in `sdg/config/flow-training.yaml` and the model that chooses tools can be different. See "Two places the model is configured".
- The scripts are plain Python. I ran them on OpenShift AI / Kubeflow Pipelines (Option A), and I'd do that again for a real curriculum. Option B is the same scripts on a laptop, which is enough for a first look.

## Full environment setup

Three separate things have to be up and talking to each other before the
"Deployment" section below does anything useful: the MCP Gateway (and
Keycloak behind it), a teacher model, and the Langflow agent. None of them
live in this repo's `sdg/` package — `sdg/` is just the generation and
evaluation scripts. Get these three running and verified, in this order,
before touching `run-generation.py`.

### Phase 1: MCP Gateway + Keycloak

The gateway has to front the domain MCP servers, with Keycloak in front for
auth. I used [this gateway + server set](https://github.com/ravisharma5/telco-mcp-servers-and-simulators)
— deployment manifests, the MCP servers themselves, Keycloak, and the Nokia
SR Linux lab mcp-telecom talks to. Follow that repo's own "Deploy order"
section end to end; don't duplicate it here. It already creates the OIDC
client this pipeline needs (`sdg-pipeline`, `client_credentials` grant) as
part of `configure-keycloak.sh` — note down the client ID/secret it
produces, you'll need them below.

Any gateway fronting the same tool domains works, not just that one.
`sdg/config/seed-scenarios.yaml` assumes these are present:

- TMF642 (alarms)
- TMF628 (performance / measurement jobs)
- TMF621 (trouble tickets)
- NWDAF (network analytics)
- CAMARA (device location)
- a device-layer server (interfaces, BGP, show commands)

Only have some of these domains? Trim `seed-scenarios.yaml` to match, or
write your own scenarios against your own tools.

**Verify before moving on**: get a token from Keycloak via
`client_credentials`, call the gateway's `tools/list` with it, confirm your
domains show up. `materialize_seeds.py` (step 1 of "Deployment" below) does
exactly this and **fails loudly** if a `tool_subset` name doesn't resolve —
by design, so a naming mismatch surfaces immediately instead of quietly
producing broken seeds you don't notice three steps later — but it's worth
checking with a plain `curl` first so you know whether a failure there is
the gateway or the pipeline's own config.

### Phase 2: teacher model

An OpenAI-compatible or chat-completions endpoint with function calling. I
ran a self-hosted Gemma 4 31B on vLLM; anything LiteLLM supports should
work, including a hosted API like Gemini. More on the exact tradeoffs
further down in "Two places the model is configured."

**Verify before moving on**: a plain `curl` to the endpoint's
`/v1/chat/completions` with a `tools` parameter set, confirming it returns
a proper `tool_calls` response, not just plain text. This is also where
you'd catch a `max_tokens` that's too low for a reasoning model before it
costs you a wasted pipeline run — see "Stream if a load balancer is in
front of the model" under "What I learned."

### Phase 3: Langflow (the agent)

The teacher model and the agent are two different things. `model_config` in
`flow-training.yaml` handles question generation and quality scoring, and
never talks to the MCP Gateway. The actual tool-calling conversation,
discovering tools, deciding which to call, executing them, building the
trajectory, runs through Langflow, which `sdg_hub`'s `AgentBlock` delegates
to. Langflow needs its own model configured too, separately from
`model_config` — nothing stops you from pointing it at the same self-hosted
model you're using as the teacher, and that's the simplest way to start.

None of this needs OpenShift. I ran Langflow as a plain StatefulSet on
OpenShift because that's what the rest of this project sat on, but Langflow
itself is just a regular Python app with no OpenShift-specific dependency.
The standard options work as-is on any VM or Kubernetes cluster:

```bash
# Local process or VM
pip install langflow -U
langflow run

# Or as a container
docker run -p 7860:7860 langflowai/langflow:latest
```

On your own Kubernetes cluster, that's a plain `Deployment` + `Service`, no
`Route` and no special security context needed. Two env vars actually
mattered in this project once real load showed up, worth setting from the
start instead of hitting them later:

- `LANGFLOW_DATABASE_URL` — Langflow defaults to SQLite on local disk, which
  works fine for a single pod but won't survive a reschedule losing its
  volume, and can't be shared if you ever want more than one replica.
  Point it at Postgres instead once this matters to you.
- `LANGFLOW_DEACTIVATE_TRACING=true` — Langflow's run tracing writes a row
  per agent step into its own database. At SDG volume that grew one
  instance's database to ~23 GB and caused "database is locked" stalls.
  `sdg/openshift/langflow-values.yaml` sets it.
- `LANGFLOW_NUM_WORKERS` — this, not CPU or memory, turned out to be the
  real concurrency ceiling. Raising `GENERATION_MAX_CONCURRENCY` in
  `run-generation.py` without raising this in lockstep just queues the
  extra requests past the connector's timeout. See "The slow part ignores
  max_concurrency" under "What I learned" for how this was found.

If you're on OpenShift/Kubernetes and would rather install via Helm than
hand-write a Deployment, `langflow-ide` is a published chart and that's
actually what this project runs in production. The two env vars above,
plus the resource sizing that held up under real load, are captured as a
values file: `sdg/openshift/langflow-values.yaml`, with the full
`helm install`/`helm upgrade` commands in its header comment. It also
needs `sdg/openshift/langflow-postgres.yaml` and
`create-langflow-db-secret.sh` for the external Postgres it points at.
The chart has no `secretKeyRef` support for the Langflow superuser
password or encryption key, so those two are generated fresh and passed
via `--set` at install time, never committed to a file.

Once Langflow is running:

1. Log in and import `sdg/config/langflow-flow-backup.json` — the actual
   flow this pipeline was built against, Agent component, MCP Tools
   component, and system prompt included, so you're not building it from a
   blank canvas. It ships with a placeholder gateway URL
   (`https://your-mcp-gateway.example.com/mcp`); point the MCP Tools
   component at your own gateway instead.
2. Point the model component at your own teacher model endpoint and API
   key. The flow's default references the self-hosted vLLM model this
   project used (`redhataigemma-4-31b-it`) — swap it for yours.
3. Grab the flow's ID from the Langflow UI (it's in the URL once the flow
   is open) and build `LANGFLOW_URL` as
   `http://<your-langflow-host>:7860/api/v1/run/<flow-id>`. Create an API
   key under Langflow's settings for `LANGFLOW_API_KEY`.
4. Verify the whole path end to end before running anything real:
   `sdg/scripts/verify-langflow-mcp.sh` does the MCP session handshake
   against your gateway, confirms Langflow can discover its tools, and
   confirms it can actually call one.

The system prompt is already in the flow backup above, but if you're
writing your own from scratch, start from
`sdg/config/langflow-agent-system-prompt.md` — and read "One missing prompt
line" under "What I learned" first. A telecom-specific addition I tried
there looked like a clean win on one test question and then broke three
previously-reliable scenarios elsewhere, so don't assume a prompt tweak
that fixes one gap is free.

### Phase 4: run the pipeline

Once `verify-langflow-mcp.sh` passes, everything external to this repo is
up: Gateway, Keycloak, teacher model, agent. The rest is this repo's own
scripts, covered in "Deployment" below. Run a `--dry-run` before anything
else — see "Dry run" further down for why, it catches exactly the kind of
problem that's expensive to find three hours into a full tier instead of
in a 10-example test.

## Deployment

Both options write the same files.

### Option A: OpenShift AI / Kubeflow Pipelines

This is what I ran. A failure in tier 4 leaves tiers 1-3 on disk. Generation tasks are cached, so a resubmit after an infra problem skips tiers that already finished. Artifacts stay in object storage, which is easier to inspect than pod logs.

`sdg/openshift/` and `sdg/pipelines/` contain:

- `Dockerfile` packs `sdg_hub` and this repo's `sdg/` package into one image. Build from the repo root:

  ```bash
  oc new-build --binary --name=sdg-pipeline --strategy=docker
  oc start-build sdg-pipeline --from-dir=. --follow
  ```

- `sdg-dspa.yaml` is a `DataSciencePipelinesApplication`, OpenShift AI's Kubeflow Pipelines server. Artifacts go to [Garage](https://garagehq.deuxfleurs.fr/), a self-hosted S3 store, via `garage.yaml`. I moved off MinIO after its public images started returning "unauthorized" on anonymous pull. That was a distribution policy change midway through the project.

- `sdg-dspa-submit-rbac.yaml` is a `RoleBinding`. The DSPA operator will not create it, because it doesn't decide which identity may call the API. Without the binding, `kfp.Client()` gets a 403.

- `sdg-dry-run-job.yaml` is a plain Kubernetes `Job`. Use it for a single cluster run when you don't want a DSPA.

- `sdg/pipelines/sdg_production_pipeline.py` is the pipeline. One task per curriculum tier, so a late failure keeps the earlier tiers. Generation tasks have caching on. After generation, the coverage report and evaluation run in parallel.

Order I used:

1. Apply the `sdg-dspa-s3-credentials` Secret, then `garage.yaml`, then `sdg-dspa.yaml`. Wait until the DSPA reports `Ready`.
2. Apply `sdg-dspa-submit-rbac.yaml`.
3. Build and push the image (`Dockerfile` above).
4. Create the Secrets the pipeline reads: `keycloak-client-secret-sdg-pipeline`, `maas-rhdp-api-key` (or your model API key), and `langflow-api-key-sdg-pipeline`.
5. Compile and submit:

   ```bash
   pip install kfp kfp-kubernetes
   python3 -m sdg.pipelines.sdg_production_pipeline
   # Submit with kfp.Client() to the DSPA's in-cluster API server
   # on port 8443. The external Route sits behind an OAuth proxy,
   # which makes scripted submission awkward. An in-cluster pod
   # using its own ServiceAccount token is simpler.
   ```

On a Kubeflow Pipelines install that isn't OpenShift AI, `sdg_production_pipeline.py` should still run. Replace `sdg-dspa.yaml` with your artifact storage, and set the `IMAGE` constant to the registry you push to.

### Option B: plain Python

No cluster. Fine for a first run on a laptop or VM that can reach the MCP Gateway and the model endpoint. Once tiers take hours, Option A's cache and per-tier tasks are worth the setup.

```bash
pip install "sdg-hub==0.9.4" jsonschema pyyaml pandas requests

export VLLM_API_KEY="..."          # or GEMINI_API_KEY, see note below
export LANGFLOW_API_KEY="..."
export CLIENT_SECRET="..."         # Keycloak/OIDC client secret for the MCP gateway
export VLLM_API_BASE="https://your-model-endpoint.example.com/v1"
export LANGFLOW_URL="http://your-langflow-host:7860/api/v1/run/<your-langflow-flow-id>"
export GATEWAY_URL="https://your-mcp-gateway.example.com/mcp"
export KEYCLOAK_URL="https://your-keycloak.example.com"

# 1. Materialize seeds from your gateway's tools/list
python3 -m sdg.scripts.materialize_seeds --gateway-url "$GATEWAY_URL" \
  --keycloak-url "$KEYCLOAK_URL" --client-id <your-client-id>

# 2. Dry run first. A handful of examples is enough to check the OSFT
#    format with the training team before you spend real compute.
python3 -m sdg.scripts.run-generation --dry-run

# 3. Full run. Pass the tiers you want, or all 5.
python3 -m sdg.scripts.run-generation \
  --tiers single_tool,parallel,sequential,multi_turn,closed_loop

# 4. Column mapping, OSFT validation, dual-format delivery
python3 -m sdg.scripts.run-evaluation

# 5. Which tools were actually called, against what the scenarios asked for
python3 -m sdg.scripts.tool_coverage_report \
  --input sdg/data/raw/some_tier_raw.jsonl --output-dir sdg/data/raw/

# 6. Optional: if multi_turn's single-exchange attempts cover most but not
#    all of a scenario's tools, extend them with a real follow-up turn
#    instead of re-running generation from scratch. See "multi_turn was
#    never actually multi-turn" above for why this exists.
python3 -m sdg.scripts.run-multiturn-followup \
  --input sdg/data/raw/multi_turn_coverage_failed.jsonl \
  --seeds sdg/config/seed-scenarios.yaml \
  --output sdg/data/raw/multi_turn_raw.jsonl \
  --rejected-output sdg/data/raw/multi_turn_still_failed.jsonl
```

Output goes to `sdg/data/delivery/{single-turn,multi-turn}.jsonl`.

If `run-generation.py` dies partway, start again with `--tiers` set to whatever is left. That's fine for a dry run. It gets old at full volume.

## Dry run

Run this before anything real, especially the first time you've pointed the
pipeline at a new teacher model, a new agent, or a new gateway:

```bash
python3 -m sdg.scripts.run-generation --dry-run --output-dir sdg/data/raw/dry-run
```

Ten examples, same flow as a full run, every step included: seed
materialization, exploration, question generation, quality scoring, the
actual tool-calling trajectory. It's cheap, and it's a much better place to
find a broken agent connection, a tool-calling format mismatch with your
specific model, or a quality-scoring prompt that doesn't fit your model's
token budget, than three hours into a full tier. "Stream if a load balancer
is in front of the model" and "Two places the model is configured" under
"What I learned" below are both the kind of thing a dry run surfaces fast —
worth reading either way, but especially if your dry run doesn't come back
clean.

A dry run finishing without errors doesn't mean the output is good, only
that nothing crashed. Actually read the 10 rows it produces before trusting
it. Worth a second look at `run-evaluation.py`'s output on the same sample,
since this is also the checkpoint where a tool-coverage or OSFT-format
problem is cheapest to catch.

## Example run

From a run I did: all 5 curriculum tiers, the 21 scenarios in `seed-scenarios.yaml`, one Gemma 4 31B replica. Files are in [`examples/first-production-run/`](examples/first-production-run/): `single-turn.jsonl`, `multi-turn.jsonl`, the coverage report, and a 6-row sample of the coverage-gate failures.

106 examples came out:

| Tier | Examples |
|---|---|
| single_tool | 66 |
| parallel | 25 |
| sequential | 5 |
| multi_turn | 10 |
| closed_loop | 0 |

Three tools were never called in any of those 106 examples:

- `telecomshow_interface_detail`
- `tmf628retrieveTrackingRecord`
- `tmf642acknowledge_alarm`

I first read the zero in `closed_loop` as a broken tier. The misses line up with those three names, and they show up in other tiers too. Two of the four `sequential` scenarios need one of them and also produced nothing. Every scenario that listed any of the three failed the coverage gate on every attempt. Scenarios that left them out completed, including ones with several dependent calls.

A NOC engineer pulls interface detail while correlating an alarm, checks a tracking record after listing a performance job, and acknowledges an alarm they're already working. The question doesn't have to name the tool. The schemas and arguments are ordinary. The model still never called them.

### What this means if you're fine-tuning an SLM for telecom

I tested this specific gap against a frontier model (Gemini) to rule out "the model just isn't strong enough." It had the identical default gap, same tools skipped, same pattern. My first theory was a missing instruction in the agent's system prompt, not a bigger model — I tried that fix twice, against the real pipeline, and neither version held up. Full story in "One missing prompt line" under "What I learned," further down, but the short version: **this gap didn't respond to system-prompt engineering with either model.** Two different instructions, one scoped and one unconditional, both failed to close it — and the unconditional one broke three previously-reliable scenarios in other tiers while fixing nothing.

That's a more interesting result than "the fix worked," honestly. It means:

- This isn't a capacity problem. A 31B open model and a frontier hosted
  model made the identical mistake by default, and neither could be
  reliably talked out of it with agent instructions. Telecom NOC escalation
  convention — when to correlate before you escalate, which diagnostic to
  pull for which fault type — isn't common enough in general training data
  for *any* general-purpose model to reproduce it reliably out of the box,
  regardless of scale or prompting.
- It's also not a prompting problem, at least not one I could solve. The
  instruction either didn't fire reliably (sdg_hub's own question-generation
  step doesn't consistently phrase investigative scenarios as investigative,
  so a scoped instruction's precondition often never triggers) or, made
  unconditional to force it to fire, actively taught the model to pad
  simple, explicit-step tasks with tool calls nobody asked for.
- A system prompt fix, even a working one, is only as durable as every
  integration that remembers to include it, correctly, forever. That's a
  real risk for an SLM specifically, because the whole reason to choose an
  SLM over a frontier model is usually to deploy it cheaply and widely
  on-prem, at the edge, across many tools and teams. The more places a
  model gets embedded, the less realistic it is that every integration
  carries the exact right operating instructions.
- Fine-tuning moves the fix from "something every deployment has to get
  right" to "something the model already does." Given prompting didn't
  close this gap on either model tested, fine-tuning (with training data
  from a teacher that *can* do this reliably) looks like the actual next
  step, not a nice-to-have.

So the practical case for this pipeline is: generate examples that
specifically target the handful of tools and workflows a given base model
skips by default, verify that with a real coverage gate instead of
assuming, and — where the gap doesn't close with the current teacher, as
happened here — swap in a stronger teacher for exactly those scenarios
rather than trying to prompt your way out of it. That's the concrete ask:
a stronger teacher (or multi-turn access to one) scoped to `closed_loop`'s
TMF628/NWDAF performance-correlation workflow and the device-layer
disambiguation gap (`telecomshow_interface_detail` vs. similar-sounding
tools), not a general capacity upgrade across the board.

### Second production run (2026-10-15): swapped the teacher, re-ran all 5 tiers

I followed through on the ask above. Vertex AI's Gemini was the first choice
of hosted API, but it hit a real IAM wall: the service account's
`GOOGLE_APPLICATION_CREDENTIALS` auth worked, but the account had zero role
bindings on the GCP project and I didn't have `setIamPolicy` rights to grant
`roles/aiplatform.user` myself — a people/access problem, not a technical
one. The Gemini Developer API (AI Studio) sidesteps GCP IAM entirely: a
plain API key via `GEMINI_API_KEY`, which LiteLLM picks up automatically.
`model_config.model` became `gemini/gemini-3.8-flash`, no other code
changes. Confirmed end to end in a real KFP run before trusting it — same
flow, same gate, just a different `model:` line.

All 5 tiers, files in
[`examples/second-production-run/`](examples/second-production-run/):

| Tier | Examples (first run, Gemma 4) | Examples (this run, Gemini) |
|---|---|---|
| single_tool | 66 | 241 |
| parallel | 25 | 61 |
| sequential | 5 | 45 |
| multi_turn | 10 | 7 (the pipeline itself produced 0 — see below) |
| closed_loop | 0 | 2 |

Total: 356, not 349 — the table counts what's actually in
`examples/second-production-run/`'s delivery files, after the multi_turn
follow-up work below landed.

Don't read too much into the raw counts side by side — the two runs sampled
a different number of attempts per tier, so this isn't a controlled A/B.
But the direction is real and worth noting: `sequential` and `closed_loop`
both moved off their floor with the stronger teacher (`closed_loop` 0 → 2),
without touching the system prompt or the coverage gate. That's consistent
with the capacity theory from the first run — it's just that a frontier
model being *available as the actual teacher*, not just spot-tested on one
scenario, is a different experiment than what I'd run before. It's still
not a full fix: 2 of 5 `closed_loop` scenario types survived, not 5 of 5.
Swapping the teacher narrowed the gap; it didn't close it.

The pipeline itself produced exactly 0 `multi_turn` examples this run, same
as before the teacher swap — a different, more fundamental finding than the
first run's 10, not a regression from it. Full story below, including how 7
of those 0 became real examples anyway.

## Scaling to more samples

`seed-scenarios.yaml` has 47 total seeds after parameter expansion (28
single_tool, 5 parallel, 6 sequential, 3 multi_turn, 5 closed_loop). At
`multiply_tool_rows.num_samples=20`, a full production run yielded 356 final
rows after quality and tool-coverage filtering — about 7.6 usable rows per
seed.

If you just want more volume, there are two separate knobs, and they're not
interchangeable:

- `sdg/config/flow-training.yaml`'s `runtime_params.multiply_tool_rows.num_samples`
  controls how many resampled candidates each seed produces before
  filtering. Output scales roughly linearly with this, but only roughly —
  it's resampling the same seed, not writing new questions.
- `sdg/config/seed-scenarios.yaml` is where real diversity comes from: more
  scenarios, more parameter combinations, more tool subsets per tier.

Don't try to hit a big target by cranking `multiply_tool_rows.num_samples`
alone. Getting from 356 to, say, 20,000 that way means pushing it past
1,000 — more than 50x anything this pipeline has actually been run at.
Past a certain point you're also just resampling the same 47 narrow
templates hundreds of times each, which buys very little real diversity no
matter how cheap each sample is. Grow the seed catalog first (an LLM can
draft new scenarios for `seed-scenarios.yaml` reasonably well, you still
need to review them), then raise the multiplier a moderate amount on top of
that, and budget real wall-clock time for teacher-model throughput at that
concurrency — every run so far has been bottlenecked there, not by
infrastructure.

### multi_turn was never actually multi-turn

I went looking for why `multi_turn` dropped from 10 to 0 and found something
more fundamental than a flaky scenario: `sdg_hub==0.9.4` ships 16 flows, and
exactly one of them — `MCP Server Distillation`, the one this whole pipeline
runs — does agentic tool-use generation at all. It is single-exchange only.
Every tier, including `multi_turn`, runs the identical one-question,
one-trajectory, one-answer flow. `seed-scenarios.yaml`'s `follow_up_prompts`
field looks like it should drive a second conversational turn; its own
comment says otherwise — it's documentation of original intent, not a
literal flow input. The expectation seems to have been that a 3-tool
`multi_turn` scenario would naturally produce one question needing all 3
tools, the same way 2-tool `parallel`/`sequential` scenarios do. In
practice the question-generator doesn't reliably scale that up to 3, so the
coverage gate (sized for a real two-turn conversation) rejected every
`multi_turn` attempt on every tier run so far, including this one: 57
attempts, 57 coverage-gate failures, 0 survivors.

Rather than re-run the (expensive) exploration + question-generation step
hoping for a better roll, I reused those 57 already-generated,
already-quality-checked single-exchange attempts and extended each one with
a real second turn: take the first exchange's question + tool trace +
answer, append the scenario's `follow_up_prompts` text as a new user
message, and replay it through the exact same Langflow agent connector
`AgentBlock` uses internally (`ChatAgentRequest` / `connector.send()`,
traced from `sdg_hub`'s own source rather than guessed). That script is
[`sdg/scripts/run-multiturn-followup.py`](sdg/scripts/run-multiturn-followup.py).

Doing this for real instead of just patching the flow and hoping taught me
a few things I wouldn't have guessed from reading the seed scenarios cold.

Not every first turn is a valid setup for its own follow-up. One scenario's
follow-up is "What is the status of the ticket I just created?" — which
only makes sense if turn 1 actually created a ticket. Checking the real
tool trace (not just what the question asked for) showed only 12 of 20
candidate rows had actually called `tmf621createTroubleTicket` in turn 1;
replaying the follow-up against the other 8 would've produced a
conversation built on a false premise. The script filters on the real
trace before attempting a follow-up, not on the question text.

The target-tools column and the actually-called-tools column can disagree,
and here that gap mattered more than usual. I'd assumed
`multiturn_perf_trend_followup`'s 20 candidates were all clean, since the
generated question asked for both tools in every one of them. The agent's
real tool trace only called one of the two in several rows I checked. A
follow-up about "comparing to yesterday" doesn't naturally re-trigger the
tool that got skipped, so those rows fail combined coverage the same way
they'd have failed on a single exchange — a follow-up can extend a
conversation, it can't retroactively fix an incomplete first turn.

And the mock TMF621 backend doesn't persist what `tmf621createTroubleTicket`
creates: turn 1 reports "Ticket ID: 3180," and turn 2's status lookup comes
back describing a different, unrelated, pre-seeded ticket. Real
tool-coverage gate, real second turn, still a conversation a NOC engineer
would immediately flag as wrong — worth knowing if you're using this mock
backend for anything past single-exchange testing.

7 of the 41 eligible attempts produced a genuine, coverage-passing
multi-turn conversation (the other 16 of the original 57 got filtered out
before even trying, on the prerequisite check above): 2 from
`multiturn_alarm_ticket_followup`, 5 from
`multiturn_analytics_interface_followup`, 0 from
`multiturn_perf_trend_followup` (every one of its 20 candidates hit the
target-vs-actual gap above). Not a big number, but every one of them went
through the live agent for a real second turn, not a template. It also
knocked `tmf642retrieveAlarm` off the "never called" list project-wide. The
delivery files in `examples/second-production-run/` already have these
merged in — 356 examples total, not the 349 you'd get from the first pass
through evaluation.

Running this against genuine multi-turn data for the first time also found
a real bug in `serialize_osft.py`: `_serialize_turn()` assumed every turn
has at least one tool call, and raised `ValueError("Trace has no tool
calls")` otherwise. That's the right bar for a standalone single-turn
example, but not for one turn inside a longer conversation — a passing
`multiturn_analytics_interface_followup` row's third turn was the agent
correctly asking "which interface?" instead of guessing, with zero new
tool calls, and serialization crashed on exactly that. Fixed to let a
multi-turn turn have no tool calls (`serialize_single_turn()`'s own
separate check is untouched, so a genuinely tool-free single-turn example
still correctly gets rejected). Nobody had hit this before because no
multi-turn data with more than one real tool-using turn had ever existed
to exercise it.

The mechanism is only as good as the turn-1 data it's extending, though —
for 2 of the 3 `multi_turn` scenarios here, that ceiling turned out lower
than reading the question text alone would've suggested.

## Directory structure

```
sdg/
  config/        flow-training.yaml, flow-evaluation.yaml, seed-scenarios.yaml,
                 langflow-agent-system-prompt.md
  lib/           osft_validation.py, trace_utils.py, streaming_llm_chat_block.py,
                 retrying_http_client.py (5xx retry patch for sdg_hub's agent
                 connector), debug_filter_rejections.py (logs what a quality
                 filter actually rejected, not just a row count)
  scripts/       run-generation.py, run-evaluation.py, materialize_seeds.py,
                 serialize_osft.py, tool_coverage_report.py,
                 run-multiturn-followup.py (extends already-generated
                 single-exchange rows with a real second turn -- see "multi_turn
                 was never actually multi-turn" above), *.sh helpers
  notebooks/     dry-run, exploration, and production-run notebooks
  pipelines/     Kubeflow Pipelines definition (Option A). Per-seed-chunk
                 checkpointing + task-level retry with a corrected backoff
                 policy -- see the retry comment in sdg_production_pipeline.py
                 if you're tuning this for your own failure modes.
  openshift/     Dockerfile and Kubernetes manifests (Option A).
                 sdg-dry-run-job.yaml can run on its own.
                 sdg-checkpoints-pvc.yaml backs the checkpointing above.

mcp/camara/specs/camara_location_retrieval.yaml
```

`osft_validation.py` needs that OpenAPI file for its tool-output schema check. Right now only `camararetrieve_location` has a verified response-schema mapping. The spec is a public CAMARA document, included so the check works without extra setup. The MCP servers and the gateway are outside this repo -- see
[telco-mcp-servers-and-simulators](https://github.com/ravisharma5/telco-mcp-servers-and-simulators).

## What I learned running this

These are the ones that cost me time.

### No separate eval flow

I expected `sdg_hub` to ship an evaluation flow for format, execution, and semantic checks. In the version I installed, those checks already run inside the training flow. `run-evaluation.py` maps columns, validates OSFT, and writes the delivery files.

### Stream if a load balancer is in front of the model

A non-streaming completion stays quiet until the whole response is ready. Slow decode can outlast the balancer's idle timeout, and the symptom is a 504 that a retry doesn't reproduce. `sdg/lib/streaming_llm_chat_block.py` patches `sdg_hub`'s `LLMChatBlock` so it streams internally. Import that before you load a flow. When I chased random 504s, this was the cause.

### One missing prompt line (that turned out not to be the fix)

On closed-loop scenarios the teacher model called 2 of the 5 tools it was supposed to: list an alarm, open a ticket. It left the performance-correlation calls alone, including across resamples. My first theory was a missing instruction in the Langflow agent's system prompt — it had nothing telling it when to keep investigating versus act immediately. I validated this against a single, hand-picked, already-investigative question replayed through a live multi-turn loop against both Gemma 4 and Gemini: adding one line ("gather full diagnostic context before escalating, never act on one data point when correlating tools are available") took both models from 2/5 to 4-5/5 tools on that specific question. Looked like a clean win.

It wasn't, once tested against the real pipeline instead of one replayed question. Two attempts:

**Attempt 1 — scoped to tasks that imply investigation**, with an explicit carve-out for tasks that give exact steps (to protect `single_create_trouble_ticket`-style scenarios from picking up unneeded tool calls):

> **Investigating network issues**
> - When a task asks you to detect, correlate, diagnose, or investigate a problem (rather than listing the exact steps to take), check every diagnostic domain that could be relevant before you conclude or escalate — alarms, performance/analytics data, and device/interface-level details are often independent signals that corroborate or rule out each other. Do not stop at the first tool that returns a plausible signal (e.g. an alarm) if the task implies a broader investigation.
> - When a task instead asks for a specific, explicit action or a defined sequence of steps, do exactly that — do not add investigative tool calls that were not implied by the task.

Result: **0/3 closed_loop scenarios passed** — no better than no fix at all. Cause: sdg_hub's own question-generation step usually phrases even the "investigative" scenarios as direct two-step requests ("check alarms, open a ticket if you find any") rather than open-ended investigations, so the instruction's precondition rarely fired. The one scenario whose generated question *was* genuinely investigative still failed — the model called an unrelated tool (`telecomlist_devices`) instead of the intended `telecomshow_interfaces`/`telecomshow_interface_detail`, a tool-disambiguation miss the instruction doesn't address at all.

**Attempt 2 — the unconditional version** (the exact line validated in the single-question test, no carve-out): also **0/3 closed_loop scenarios passed**. Zero improvement on the target problem. And regression-testing it against `single_tool` and `parallel` (previously 0 coverage failures in either tier) turned up **3 new failures**: `single_list_performance_jobs`, `parallel_analytics_and_interfaces`, `parallel_location_and_analytics` — scenarios with one or two explicit tools and no investigation implied, now padded with tool calls nobody asked for.

I reverted the system prompt to Langflow's stock template. Neither version earned its complexity. The single-question replay test was real evidence, but it only tested "does this help when the question is already phrased investigatively" — it couldn't surface either sdg_hub's own question-phrasing inconsistency or the unconditional version's cost to unrelated scenarios, and both turned out to matter more than the original result suggested.

If you're setting up your own Langflow agent: check `tool_coverage_report.py`'s per-scenario breakdown for which tools your teacher model skips by default, and don't assume a system-prompt tweak will close it before you've tested the *specific failing scenario* against the real pipeline — not a hand-picked replayed question. The stock prompt (no telecom-specific addition — it didn't survive testing) is at `sdg/config/langflow-agent-system-prompt.md`, with the full story linked from there.

### Coverage failures

For a scenario with a known `tool_subset`, `run-generation.py` resamples up to 3 times when a trajectory misses a required tool. After that it writes the row to `*_coverage_failed.jsonl` and moves on. Run `tool_coverage_report.py` on the output. A run can look fine by example count while a few tools are absent from all of it.

### The slow part ignores max_concurrency (until you find the real knob)

`LLMChatBlock` steps (question generation, quality judging) honor `max_concurrency`. The `AgentBlock` steps that call tools looked like they didn't, in early testing — they ran one after another regardless of the setting, and a curriculum tier took 2 to 3.5 hours with one self-hosted model replica.

The real cause wasn't `AgentBlock` ignoring concurrency, it was Langflow itself. Langflow runs as a single-replica app backed by its own database (SQLite by default, Postgres if you've pointed `LANGFLOW_DATABASE_URL` at one) — it can't be horizontally scaled the normal way, a second replica would start with an empty flow and no tools configured. What actually controls how many requests it handles at once is `LANGFLOW_NUM_WORKERS`, a separate setting from `GENERATION_MAX_CONCURRENCY`. Confirmed live with `oc adm top`: at `GENERATION_MAX_CONCURRENCY=8` and the default worker count, Langflow was using a small fraction of its CPU limit, nowhere near compute-bound, meaning the worker count was the actual ceiling, not resources. Raise both together — `GENERATION_MAX_CONCURRENCY` in `run-generation.py` and `LANGFLOW_NUM_WORKERS` on however you're running Langflow — or the extra requests just queue up past the connector's timeout instead of actually running concurrently.

### LiteLLM gateways cache identical requests

If your teacher model sits behind a LiteLLM proxy with caching enabled,
repeated generation prompts come back as identical samples — the proxy
answers from cache instead of sampling again. Disable caching for SDG calls
by adding `extra_body: {cache: {no-cache: true}}` to `model_config` in
`sdg/config/flow-training.yaml`. Endpoints without a LiteLLM cache don't
need it.

### Two places the model is configured

`model_config` in `sdg/config/flow-training.yaml` is what `sdg_hub` uses for its own calls: question generation and quality judging. Pointing that at a hosted API is a one-line change, `gemini/<model-name>` plus an API key.

Tool choice happens in Langflow's Agent component, configured in Langflow. Changing `model_config` leaves that alone. To have a hosted model pick tools, point the Langflow agent at it.

If a run looks weak, try the stronger model on the scenarios that are actually failing, with real multi-turn calls against the live gateway — not a one-shot check. I first suspected a system-prompt fix would be enough and it wasn't; see "One missing prompt line" for why that didn't hold up and what I'd actually try next for this specific gap.

### Why flow-training.yaml mentions LiteLLM

`sdg_hub`'s `LLMChatBlock` sends every call through LiteLLM's `acompletion()`. That's how the block is built, even when the endpoint already speaks OpenAI's API. The `hosted_vllm/<model-name>` prefix tells LiteLLM to forward the request to `api_base` as-is. Set `api_base` to whatever fronts the model: a gateway proxy, vLLM, anything serving `/v1/chat/completions`.

I haven't checked whether Langflow's Agent component also goes through LiteLLM, or calls an OpenAI-compatible endpoint on its own. Look there if you want LiteLLM off that path.

## Troubleshooting

`yaml.safe_load` leaves `${VAR}` alone. The pipeline scripts expand env vars after loading the YAML, including bash `${VAR:-default}`, which `os.path.expandvars()` doesn't handle. A literal `${SOME_VAR}` in an error means some other code loaded the file.

Empty tool-call arrays: the model server's tool-call parser probably doesn't match the model. vLLM's `--tool-call-parser` takes model-specific values. The wrong one can return no tool calls and no error.

`EmptyDatasetError` from a quality-filter block can be legitimate. I hit it when an entire resample batch failed the quality gate on a hard seed. `run-generation.py` counts that attempt as zero survivors and continues. Custom retry logic around `flow.generate()` should do the same.

Empty tool traces from the agent: confirm the MCP handshake completes (`Mcp-Session-Id` on the `initialize` response), and that Langflow's MCP Tools component is wired to the Agent's `tools` input. A component sitting unconnected on the canvas is unused.

## Thanks

None of this is built from scratch — it leans heavily on other people's work:

- [`sdg_hub`](https://github.com/Red-Hat-AI-Innovation-Team/sdg_hub) (Red Hat
  AI Innovation Team) is the actual generation engine. The `MCP Server
  Distillation` flow, the tool-use agent blocks, the checkpointing — this
  pipeline is a thin layer of curriculum design and glue code around it.
- [Langflow](https://github.com/langflow-ai/langflow) is the agent runtime
  that actually drives tool calls against the MCP Gateway.
- [LiteLLM](https://github.com/BerriAI/litellm) is what lets this point at
  either a self-hosted vLLM endpoint or a hosted API like Gemini with a
  one-line config change.
- Google's [Gemini Developer API](https://ai.google.dev/) is the teacher
  model behind the second production run.
- [Kubeflow Pipelines](https://www.kubeflow.org/docs/components/pipelines/)
  and OpenShift AI's Data Science Pipelines are what turned this from
  notebooks into something that survives a node dying mid-run.
- [Garage](https://garagehq.deuxfleurs.fr/) is the S3-compatible object
  store behind every pipeline artifact.

And thanks to Farbod's team for being the actual audience for this —
reviewing format, pushing on the closed_loop/sequential gaps, and giving us
a reason to go find a stronger teacher model instead of just shipping
whatever the first run produced.
