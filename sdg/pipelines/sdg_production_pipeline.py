"""OPTIONAL: Kubeflow Pipelines (KFP) orchestration for this SDG pipeline.

Not required to generate data -- see the repo root README for the plain
Python quick start, which works anywhere. This file is here as a reference
for running the pipeline on a Kubeflow Pipelines installation (including,
but not limited to, OpenShift AI's Data Science Pipelines). It references a
few things specific to the environment it was written against that aren't
included in this repo and that you'll need to adapt for your own cluster:
  - An OpenShift AI DataSciencePipelinesApplication (or any Kubeflow
    Pipelines install) with S3-compatible artifact storage configured.
  - A built container image at the `IMAGE` constant below (see
    sdg/openshift/Dockerfile).
  - Kubernetes Secrets matching the names in `_CLIENT_SECRET_SECRET` /
    `_VLLM_KEY_SECRET` / `_LANGFLOW_KEY_SECRET` below.

KFP (Kubeflow / OpenShift AI Data Science Pipelines) definition for the
SDG production pipeline: generate tool-calling examples per tier (with the
tool-coverage rejection-sampling gate in run-generation.py),
report tool coverage, and run the three-stage evaluation + OSFT delivery.

Runs against a Kubeflow Pipelines install (we used OpenShift AI's
DataSciencePipelinesApplication) in `<your-namespace>`, with artifacts
stored in an S3-compatible bucket (we used Garage, see
sdg/openshift/garage.yaml, wired as the DSPA's externalStorage) --
every declared Output[Dataset]/Output[Artifact]
below is uploaded there automatically by the KFP driver, which is what
makes a pipeline run's raw examples, coverage report, and delivery files
all independently inspectable/downloadable from the RHOAI Dashboard's
Pipelines > Runs > Artifacts view after the fact, not just from pod logs.

One task per tier: an earlier design ran all 5 tiers inside a single
`generate_examples` step. KFP only uploads a step's artifacts once the whole
step finishes, so a failure deep into tier 4 or 5 (an EmptyDatasetError from
a coverage-gate resample killed a run hours in, once) lost every earlier
tier's output too, forcing a full restart.
Splitting into `generate_tier(tier=...)` called once per TIERS entry means
each tier's raw_output is its own artifact, persisted independently --
a later tier's failure no longer erases earlier tiers' work. Tier tasks are
chained sequentially via `.after()` (not run in parallel) on purpose: they
all hit the same shared vLLM/Langflow backend, and parallelizing 5 tiers on
top of `GENERATION_MAX_CONCURRENCY` (already raised from 1 to 4 within a
single tier, see run-generation.py) would stack two untested concurrency
changes at once. Revisit removing `.after()` for a speed win only after this
sequential-but-resilient shape has proven out.

All steps use the same pre-built image (sdg/openshift/Dockerfile), which
bakes sdg_hub + this repo's sdg/ package together -- see that Dockerfile's
header comment for the build/push commands.

Usage (compile only):
    python -m sdg.pipelines.sdg_production_pipeline

Usage (compile and submit a run):
    python -m sdg.pipelines.sdg_production_pipeline --submit \\
        --host https://<sdg-dspa-api-server-route> --token $(oc whoami -t)
"""
import argparse

from kfp import dsl, compiler, kubernetes
from kfp.dsl import Artifact, Dataset, Input, Output

# Built via: oc new-build --binary --name=sdg-pipeline -n <your-namespace> --strategy=docker
#            oc start-build sdg-pipeline --from-dir=. -n <your-namespace> --follow
# (build context = repo root, see sdg/openshift/Dockerfile)
IMAGE = "<your-registry>/sdg-pipeline:latest"

# Fixed curriculum tiers (sdg/config/seed-scenarios.yaml) -- one generate_tier
# task per entry, known at pipeline-definition time (not a runtime list), so
# each gets its own named output artifact rather than a dynamic ParallelFor
# collection.
TIERS = ["single_tool", "parallel", "sequential", "multi_turn", "closed_loop"]

# Secret names already present in <your-namespace> (same ones sdg-dry-run-job.yaml
# and the mcp-token-refresher CronJob use) -- not created by this pipeline.
_CLIENT_SECRET_SECRET = "keycloak-client-secret-sdg-pipeline"
_VLLM_KEY_SECRET = "maas-rhdp-api-key"
_LANGFLOW_KEY_SECRET = "langflow-api-key-sdg-pipeline"

# PipelineTask.set_env_variable() only accepts literal str values in this kfp
# version (kfp/dsl/pipeline_task.py), not dynamic pipeline-parameter
# references the way container command/args placeholders do -- so unlike
# gateway_url/keycloak_url/client_id below (genuine per-run knobs, wired as
# pipeline parameters), these two are fixed per-cluster serving endpoints and
# are plain constants, matching sdg-dry-run-job.yaml's hardcoded env vars.
_VLLM_API_BASE = "https://your-model-endpoint.example.com/v1"
_LANGFLOW_URL = "http://langflow.example.com:7860/api/v1/run/<your-langflow-flow-id>"


@dsl.container_component
def generate_tier(
    tier: str,
    gateway_url: str,
    keycloak_url: str,
    client_id: str,
    raw_output: Output[Dataset],
):
    """Materialize seeds from the live MCP Gateway and run the
    mcp_distillation_training flow for a single curriculum tier, gated by
    the tool-coverage rejection-sampling filter in run-generation.py's
    _run_generation(). Seed materialization re-runs per tier task (cheap --
    a single gateway call) rather than being a separate shared step, trading
    a few redundant seconds for not needing an extra artifact-passing hop.
    """
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python3", "-m", "sdg.scripts.run-generation"],
        args=[
            "--tiers", tier,
            "--output-dir", raw_output.path,
            "--gateway-url", gateway_url,
            "--keycloak-url", keycloak_url,
            "--client-id", client_id,
            # Per-seed-chunk checkpointing (run-generation.py), backed by the
            # sdg-checkpoints PVC mounted below. A fresh pod after a KFP-level
            # retry re-enters run-generation.py, which reads back existing
            # checkpoint_*.jsonl files and resumes from the last completed
            # row instead of regenerating the tier from scratch.
            "--checkpoint-dir", "/checkpoints",
        ],
    )


@dsl.container_component
def coverage_report(
    raw_single_tool: Input[Dataset],
    raw_parallel: Input[Dataset],
    raw_sequential: Input[Dataset],
    raw_multi_turn: Input[Dataset],
    raw_closed_loop: Input[Dataset],
    report: Output[Artifact],
):
    """Cross-reference every generated row's actual tool trace against its
    scenario's intended_tools (sdg/config/seed-scenarios.yaml), producing
    the JSON+Markdown report this project uses for pipeline QA and for
    deciding whether a tier needs a stronger teacher model.

    Takes one Input[Dataset] per tier (rather than a single merged input)
    since each tier now lands as its own independent artifact -- concatenates
    them here. `2>/dev/null || true` per tier directory: a tier whose every
    scenario ended up in coverage_failed (none accepted) legitimately has no
    *_raw.jsonl file, which must not fail the whole report.
    """
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["sh", "-c"],
        args=[
            'set -e; '
            'for d in "$1" "$2" "$3" "$4" "$5"; do cat "$d"/*_raw.jsonl 2>/dev/null || true; done '
            '> /tmp/all_tiers_raw.jsonl; '
            'python3 -m sdg.scripts.tool_coverage_report '
            '--input /tmp/all_tiers_raw.jsonl '
            '--seed-scenarios sdg/config/seed-scenarios.yaml '
            '--output-dir "$6"',
            "coverage_report",  # $0 -- script name, unused, required by sh -c's arg convention
            raw_single_tool.path,  # $1
            raw_parallel.path,  # $2
            raw_sequential.path,  # $3
            raw_multi_turn.path,  # $4
            raw_closed_loop.path,  # $5
            report.path,  # $6
        ],
    )


@dsl.container_component
def evaluate_and_deliver(
    raw_single_tool: Input[Dataset],
    raw_parallel: Input[Dataset],
    raw_sequential: Input[Dataset],
    raw_multi_turn: Input[Dataset],
    raw_closed_loop: Input[Dataset],
    filtered_output: Output[Dataset],
    delivery_output: Output[Dataset],
):
    """Three-stage verification (format/execution/semantic), OSFT schema
    validation, and dual-format (single-turn + multi-turn) serialization --
    sdg_hub's mcp_distillation_evaluation flow plus run-evaluation.py's
    column-mapping and validation steps.

    run-evaluation.py's --input-dir expects one directory containing all
    *_raw.jsonl files, so the five per-tier artifacts are merged into a
    scratch directory first (copy, not cat -- OSFT evaluation reads whole
    files, unlike coverage_report's single-stream concatenation).
    """
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["sh", "-c"],
        args=[
            'set -e; mkdir -p /tmp/merged_raw; '
            'for d in "$1" "$2" "$3" "$4" "$5"; do cp "$d"/*_raw.jsonl /tmp/merged_raw/ 2>/dev/null || true; done; '
            'python3 -m sdg.scripts.run-evaluation '
            '--input-dir /tmp/merged_raw --output-dir "$6" --delivery-dir "$7"',
            "evaluate_and_deliver",  # $0
            raw_single_tool.path,  # $1
            raw_parallel.path,  # $2
            raw_sequential.path,  # $3
            raw_multi_turn.path,  # $4
            raw_closed_loop.path,  # $5
            filtered_output.path,  # $6
            delivery_output.path,  # $7
        ],
    )


def _wire_env(task: dsl.PipelineTask) -> dsl.PipelineTask:
    """Attach the plain env vars + secret-backed env vars every generation/
    evaluation step needs -- both LLMChatBlocks (teacher model) and the
    AgentBlock (Langflow) read these from flow-training.yaml/
    flow-evaluation.yaml's ${VAR:-default} placeholders, not CLI args.
    """
    task = task.set_env_variable("VLLM_API_BASE", _VLLM_API_BASE)
    task = task.set_env_variable("LANGFLOW_URL", _LANGFLOW_URL)
    task = kubernetes.use_secret_as_env(
        task,
        secret_name=_CLIENT_SECRET_SECRET,
        secret_key_to_env={"CLIENT_SECRET": "CLIENT_SECRET"},
    )
    task = kubernetes.use_secret_as_env(
        task,
        secret_name=_VLLM_KEY_SECRET,
        secret_key_to_env={"api-key": "VLLM_API_KEY"},
    )
    task = kubernetes.use_secret_as_env(
        task,
        secret_name=_LANGFLOW_KEY_SECRET,
        secret_key_to_env={"LANGFLOW_API_KEY": "LANGFLOW_API_KEY"},
    )
    # If flow-training.yaml's model_config points at a hosted Gemini model
    # (gemini/<model-name>) instead of a self-hosted vLLM endpoint, LiteLLM
    # reads its API key from GEMINI_API_KEY automatically -- wire a secret
    # for it the same way as the others above, e.g.:
    #   task = kubernetes.use_secret_as_env(
    #       task,
    #       secret_name="gemini-api-key-sdg-pipeline",
    #       secret_key_to_env={"GEMINI_API_KEY": "GEMINI_API_KEY"},
    #   )
    # Left commented rather than unconditional since it's only needed on
    # the Gemini path -- the vLLM path (_VLLM_KEY_SECRET above) doesn't use it.
    return task


@dsl.pipeline(
    name="sdg-production-pipeline",
    description=(
        "Generate telecom tool-calling training examples per tier "
        "(tool-coverage gated, one artifact per tier), report coverage, "
        "and run three-stage evaluation + OSFT delivery."
    ),
)
def sdg_production_pipeline(
    gateway_url: str = "https://mcp-gateway.example.com/mcp",
    keycloak_url: str = "https://keycloak.example.com",
    client_id: str = "sdg-pipeline",
):
    tier_tasks: dict[str, dsl.PipelineTask] = {}
    previous_task = None
    for tier in TIERS:
        t = generate_tier(
            tier=tier,
            gateway_url=gateway_url,
            keycloak_url=keycloak_url,
            client_id=client_id,
        )
        # Caching ON: a resubmitted run with
        # identical tier/gateway_url/keycloak_url/client_id inputs will skip
        # a tier that already succeeded in a prior run, instead of redoing
        # it -- this is what "restart after an unrelated infra failure
        # (Langflow's disk filling up) shouldn't redo tiers 1-2" actually
        # requires, since KFP has no separate resume-from-failure mechanism
        # and TIERS is a fixed compile-time list, not a runtime parameter.
        # Tradeoff, accepted deliberately: a genuine from-scratch regeneration
        # later (new seeds, changed gateway tools, intentionally different
        # sampling) will also hit this cache and silently return old data
        # unless caching is turned back off first or some input is changed.
        # Only applied to generate_tier -- coverage_report/evaluate_and_deliver
        # stay uncached (cheap, no live-model cost, always want fresh output
        # reflecting whatever tier artifacts actually exist).
        t.set_caching_options(True)
        # Retry on task failure: a node failure mid-tier previously killed
        # the whole task outright with no automatic recovery, forcing a full
        # manual resubmit. generate_tier's own checkpoint-recovery (above)
        # already makes a fresh process attempt resume from the last
        # completed row via the shared sdg-checkpoints PVC, so a KFP-level
        # retry of the whole task is cheap -- it re-enters run-generation.py,
        # which reads back existing checkpoint_*.jsonl files and continues,
        # rather than regenerating from row 0.
        #
        # Delays (60s, 120s, 240s, 480s, 960s) are sized against two
        # real-world recovery windows, not guessed: Kubernetes' own default
        # pod-eviction/reschedule after a node goes NotReady takes ~5min (the
        # 300s NoExecute toleration), and a MachineHealthCheck-driven node
        # replacement takes up to ~10-15min (300s detection + provisioning/
        # bootstrap). A naive 3-retries/30s-start policy exhausted all
        # retries by T+210s -- entirely inside the 5min pod-reschedule
        # window, so it could never actually survive the failure it was
        # written for. This schedule puts retry 3 at T+7min (past the
        # pod-reschedule window) and retry 4 at T+15min (at the node-
        # replacement window), with retry 5 at T+31min as margin for a
        # slower-than-usual cloud-provisioning delay.
        #
        # backoff_max_duration note: despite reading like a per-retry backoff
        # cap, Argo's actual retryStrategy treats this as a ceiling on the
        # WHOLE retry node's elapsed lifetime, counted from the very first
        # attempt's start -- not the backoff waits between retries. Confirmed
        # live: a run set to 1200s (20min) ran for ~3h55m before hitting a
        # transient failure, and Argo's own node status reported "Max
        # duration limit exceeded" and refused to spawn even a single retry,
        # because the 20min budget had been exhausted hours earlier -- the
        # num_retries=5 policy above never got a chance to run at all.
        # generate_tier can run for several hours per tier, so this must
        # cover the full realistic task lifetime, not just the backoff
        # pauses. Set generously high (24h) so num_retries is the actual
        # binding constraint, not this duration cap. (See main()'s
        # post-compile patch below for a separate SDK-level clamp on this
        # same value.)
        t.set_retry(num_retries=5, backoff_duration="60s", backoff_factor=2.0, backoff_max_duration="86400s")
        t.set_cpu_request("250m").set_cpu_limit("1").set_memory_request("512Mi").set_memory_limit("1Gi")
        _wire_env(t)
        # Mount the checkpoint PVC (sdg/openshift/sdg-checkpoints-pvc.yaml,
        # applied separately -- not created by this pipeline) so
        # run-generation.py's --checkpoint-dir survives a pod restart. A
        # single RWO PVC is safe to share across all 5 sequential tier
        # tasks: they're chained via .after() below, so KFP never has two of
        # these pods running (and therefore mounting this PVC) at the same
        # time.
        kubernetes.mount_pvc(t, pvc_name="sdg-checkpoints", mount_path="/checkpoints")
        # Sequential on purpose -- see module docstring. Each tier has no
        # data dependency on the previous one; .after() is a pure ordering
        # constraint so all 5 don't hit the shared vLLM/Langflow backend
        # concurrently.
        if previous_task is not None:
            t.after(previous_task)
        tier_tasks[tier] = t
        previous_task = t

    raw_outputs = {tier: tier_tasks[tier].outputs["raw_output"] for tier in TIERS}

    # Coverage report and evaluation both only need the five tiers' raw
    # outputs -- they run in parallel with each other (coverage reporting
    # doesn't gate delivery; it's a documentation/QA artifact, not a
    # correctness filter -- the actual filtering already happened inside
    # each generate_tier task via the rejection-sampling gate).
    coverage_task = coverage_report(
        raw_single_tool=raw_outputs["single_tool"],
        raw_parallel=raw_outputs["parallel"],
        raw_sequential=raw_outputs["sequential"],
        raw_multi_turn=raw_outputs["multi_turn"],
        raw_closed_loop=raw_outputs["closed_loop"],
    )
    coverage_task.set_caching_options(False)

    evaluate_task = evaluate_and_deliver(
        raw_single_tool=raw_outputs["single_tool"],
        raw_parallel=raw_outputs["parallel"],
        raw_sequential=raw_outputs["sequential"],
        raw_multi_turn=raw_outputs["multi_turn"],
        raw_closed_loop=raw_outputs["closed_loop"],
    )
    evaluate_task.set_caching_options(False)
    evaluate_task.set_cpu_request("250m").set_cpu_limit("1").set_memory_request("512Mi").set_memory_limit("1Gi")
    _wire_env(evaluate_task)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="sdg/pipelines/sdg_production_pipeline.yaml",
        help="Where to write the compiled pipeline IR YAML.",
    )
    parser.add_argument("--submit", action="store_true", help="Submit a run after compiling.")
    parser.add_argument("--host", default=None, help="DSPA API server route (required with --submit).")
    parser.add_argument("--token", default=None, help="Bearer token, e.g. $(oc whoami -t) (required with --submit).")
    parser.add_argument(
        "--experiment", default="sdg-production", help="KFP experiment name to run under (--submit only)."
    )
    args = parser.parse_args()

    compiler.Compiler().compile(sdg_production_pipeline, args.output)

    # Work around kfp==2.9.0's PipelineTask.set_retry() hard-clamping
    # backoff_max_duration to 3600s regardless of the value passed in
    # (kfp/dsl/structures.py: `min(convert_duration_to_seconds(backoff_max_duration),
    # 3600)`) -- confirmed via source read, not a guess. This is a client-side
    # SDK limit, not an Argo platform one: Argo's own
    # retryStrategy.backoff.maxDuration is a plain duration string with no
    # such cap. Confirmed live that the 1hr clamp makes retries useless in
    # practice: generate_tier routinely runs 3-4+ hours per tier, and a run
    # capped at 3600s hit a transient failure at ~3h55m with Argo reporting
    # "Max duration limit exceeded" and refusing to spawn even one retry,
    # because the budget had been exhausted hours earlier. Patch the
    # compiled IR directly post-compile to the real intended value (the
    # generate_tier.set_retry() call above) -- Argo itself accepts this fine.
    with open(args.output) as f:
        compiled_ir = f.read()
    compiled_ir = compiled_ir.replace("backoffMaxDuration: 3600s", "backoffMaxDuration: 86400s")
    with open(args.output, "w") as f:
        f.write(compiled_ir)

    print(f"Compiled pipeline IR written to {args.output}")

    if args.submit:
        if not args.host or not args.token:
            raise SystemExit("--submit requires both --host and --token")
        import kfp

        client = kfp.Client(host=args.host, existing_token=args.token)
        run = client.create_run_from_pipeline_package(
            args.output,
            arguments={},
            experiment_name=args.experiment,
        )
        print(f"Submitted run: {run.run_id}")


if __name__ == "__main__":
    main()
