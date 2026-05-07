"""
SageMaker Ground Truth + Mechanical Turk human evaluation pipeline for DRY.

Creates a private-custom labeling job that shows MTurk public workforce workers a
prompt plus two anonymized model outputs, collects pairwise preference plus the
five rubric questions from experiments/human_eval_rubric.md, then consolidates
answers back into a CSV keyed to (prompt_id, model_id, dry_method, baseline,
seed).

Subcommands
-----------
    prepare   Build the comparison pairs locally. Writes a manifest JSONL and a
              pair-map JSON into artifacts/human_eval/<run>/. No AWS calls.
    bootstrap Provision shared AWS infra (S3 bucket, IAM roles, Lambdas). Safe
              to re-run; uses find-or-create semantics.
    launch    Upload manifest + template to S3 and create the labeling job.
              Requires explicit --confirm token after printing the cost estimate.
    status    Show labeling-job progress.
    collect   Download the output manifest and emit mturk_gt_results_*.csv plus
              a pair-level summary.

Run `python src/sagemaker_gt_eval.py --help` for details.

Ground Truth + MTurk is only available in us-east-1, so the script hard-codes
that region regardless of the environment AWS_REGION.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
import sys
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3
import botocore
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))
from prompts import generate_all_prompts  # noqa: E402

REGION = "us-east-1"
PUBLIC_WORKTEAM_ARN = (
    f"arn:aws:sagemaker:{REGION}:394669845002:workteam/public-crowd/default"
)

DEFAULT_BUCKET_PREFIX = "dry-human-eval"
DEFAULT_GT_ROLE_NAME = "DRYGroundTruthExecutionRole"
DEFAULT_LAMBDA_ROLE_NAME = "DRYGroundTruthLambdaRole"
DEFAULT_PRE_LAMBDA_NAME = "dry-gt-pre-annotation"
DEFAULT_POST_LAMBDA_NAME = "dry-gt-consolidation"

GT_FEE_PER_OBJECT = 0.08
MTURK_MARKETPLACE_FEE = 0.20

MAX_TEXT_CHARS = 2000


# Target comparisons: DRY versus each baseline (plus placebo for causal check).
BASELINES = [
    "repetition_penalty",
    "no_repeat_ngram",
    "practical_tuned_stack",
    "placebo_intervention_matched",
    "presence_penalty",
    "frequency_penalty",
]

PRIORITY_FAMILIES = [
    "stress_dialogue",
    "creative_continuation",
    "necessary_repetition",
    "exact_copy_quote",
    "structured_formatting",
    "low_loop_control",
    "long_chat",
]


# --- Pair construction ------------------------------------------------------

@dataclass
class Pair:
    pair_id: str
    prompt_id: str
    prompt_family: str
    prompt_text: str
    model_id: str
    seed: int
    method_a: str
    method_b: str
    output_a: str
    output_b: str
    dry_position: str  # "A" or "B"


def _load_raw(raw_path: Path) -> pd.DataFrame:
    rows = []
    with raw_path.open() as f:
        for line in f:
            d = json.loads(line)
            rows.append(d)
    return pd.DataFrame(rows)


def _resolve_prompt_texts() -> dict[str, dict[str, Any]]:
    return {p["id"]: p for p in generate_all_prompts()}


def build_pairs(
    raw_path: Path,
    n_pairs: int,
    seed: int = 42,
    baselines: list[str] | None = None,
    dry_method_filter: str | None = "0.8",
) -> list[Pair]:
    """Stratified sample of DRY-vs-baseline pairs from the benchmark artifacts."""
    baselines = baselines or BASELINES
    df = _load_raw(raw_path)
    df = df[df["generated_text"].astype(bool)].copy()

    dry = df[df["method_id"] == "dry"].copy()
    if dry_method_filter and "method_params" in dry.columns:
        dry["_params_str"] = dry["method_params"].apply(
            lambda v: json.dumps(v) if not isinstance(v, str) else v
        )
        filtered = dry[dry["_params_str"].str.contains(dry_method_filter, regex=False)]
        if len(filtered):
            dry = filtered

    prompt_meta = _resolve_prompt_texts()
    rng = random.Random(seed)

    key_cols = ["prompt_id", "model_id", "seed"]
    pairs: list[Pair] = []
    per_baseline = max(1, n_pairs // len(baselines))

    # Priority families first, then top up with whatever remains.
    family_order = PRIORITY_FAMILIES + [
        f for f in df["prompt_family"].unique() if f not in PRIORITY_FAMILIES
    ]

    for baseline in baselines:
        base = df[df["method_id"] == baseline]
        if base.empty:
            continue
        merged = dry.merge(
            base[key_cols + ["generated_text"]],
            on=key_cols,
            suffixes=("_dry", "_baseline"),
            how="inner",
        )
        if merged.empty:
            continue

        # Stratified pick by family.
        collected = []
        for fam in family_order:
            fam_rows = merged[merged["prompt_family"] == fam]
            if fam_rows.empty:
                continue
            take = min(len(fam_rows), max(1, per_baseline // max(1, len(family_order))))
            collected.append(fam_rows.sample(n=take, random_state=seed))
        take_df = pd.concat(collected) if collected else merged.head(0)

        if len(take_df) < per_baseline:
            remaining = merged.drop(take_df.index, errors="ignore")
            if not remaining.empty:
                extra = remaining.sample(
                    n=min(per_baseline - len(take_df), len(remaining)),
                    random_state=seed,
                )
                take_df = pd.concat([take_df, extra])

        take_df = take_df.head(per_baseline)
        for _, row in take_df.iterrows():
            prompt_text = prompt_meta.get(row["prompt_id"], {}).get("text", row["prompt_id"])
            dry_first = rng.random() < 0.5
            if dry_first:
                out_a, out_b = row["generated_text_dry"], row["generated_text_baseline"]
                method_a, method_b, dry_position = "dry", baseline, "A"
            else:
                out_a, out_b = row["generated_text_baseline"], row["generated_text_dry"]
                method_a, method_b, dry_position = baseline, "dry", "B"
            raw_id = f"{row['prompt_id']}|{row['model_id']}|{baseline}|{int(row['seed'])}"
            pair_id = hashlib.sha256(raw_id.encode()).hexdigest()[:16]
            pairs.append(
                Pair(
                    pair_id=pair_id,
                    prompt_id=row["prompt_id"],
                    prompt_family=row["prompt_family"],
                    prompt_text=prompt_text[:MAX_TEXT_CHARS],
                    model_id=row["model_id"],
                    seed=int(row["seed"]),
                    method_a=method_a,
                    method_b=method_b,
                    output_a=out_a[:MAX_TEXT_CHARS],
                    output_b=out_b[:MAX_TEXT_CHARS],
                    dry_position=dry_position,
                )
            )
        if len(pairs) >= n_pairs:
            break

    rng.shuffle(pairs)
    return pairs[:n_pairs]


# --- Ground Truth artifacts ------------------------------------------------

def write_manifest(pairs: list[Pair], path: Path) -> None:
    with path.open("w") as f:
        for p in pairs:
            obj = {
                "source": p.prompt_id,  # identifier shown in GT console
                "pair_id": p.pair_id,
                "prompt_id": p.prompt_id,
                "prompt_family": p.prompt_family,
                "model_id": p.model_id,
                "seed": p.seed,
                "method_a": p.method_a,
                "method_b": p.method_b,
                "dry_position": p.dry_position,
                "prompt": p.prompt_text,
                "output_a": p.output_a,
                "output_b": p.output_b,
            }
            f.write(json.dumps(obj) + "\n")


def write_pair_map(pairs: list[Pair], path: Path) -> None:
    path.write_text(json.dumps([p.__dict__ for p in pairs], indent=2))


TASK_TEMPLATE = r"""
<script src="https://assets.crowd.aws/crowd-html-elements.js"></script>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         max-width: 900px; margin: 0 auto; padding: 16px; line-height: 1.55; color: #1a202c; }
  .summary { background: #ecfdf5; border-left: 4px solid #059669; padding: 10px 16px;
             border-radius: 6px; margin: 8px 0 16px; font-size: 14px; }
  .box { border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 16px;
         margin: 8px 0; background: #fff; white-space: pre-wrap;
         font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; }
  .prompt { background: #f0f9ff; border-left: 4px solid #0284c7; }
  .output-a { border-left: 4px solid #16a34a; }
  .output-b { border-left: 4px solid #c026d3; }
  h2 { font-size: 16px; margin-top: 18px; color: #334155; }
  h3 { font-size: 14px; margin-top: 10px; color: #475569; }
  p { margin: 4px 0 8px; }
  label { display: block; padding: 4px 0; }
  .q { margin-top: 14px; }
</style>

<crowd-form>
  <short-instructions>
    <p><b>Quick reading task — about 2 minutes.</b></p>
    <p>You'll see a short writing prompt and two continuations of it. Pick
    which one reads better, and answer a few quick follow-up questions about
    repetition, formatting, and naturalness.</p>
    <p>No technical knowledge needed — just your reading intuition.</p>
  </short-instructions>

  <full-instructions header="What this task is">
    <p>You'll read a short prompt (often a chat or story setup) plus two
    written continuations. Tell us which continuation reads better and flag
    specific issues like stuck-in-a-loop repetition or broken formatting.</p>
    <h3>How to judge</h3>
    <ul>
      <li><b>Reads naturally:</b> grammatical, easy to follow, makes sense.</li>
      <li><b>Fits the prompt:</b> actually continues what the prompt asks for.</li>
      <li><b>Not stuck in a loop:</b> doesn't keep copying the same phrases
          over and over. (A little natural repetition like speaker labels in
          dialogue is fine.)</li>
      <li><b>Keeps formatting:</b> if the prompt expects bullets, quotes, or
          turn-by-turn dialogue, the continuation preserves that.</li>
      <li><b>Keeps required reuse:</b> if the prompt asks for a name or
          quoted line exactly, the continuation keeps it.</li>
    </ul>
    <p>There is no single right answer — use your reading intuition. If the
    two are genuinely tied, say so.</p>
  </full-instructions>

  <div class="summary">
    <b>What you'll do:</b> Read a prompt + two continuations, then answer 5
    quick multiple-choice questions. About 2 minutes.
  </div>

  <h2>Prompt</h2>
  <div class="box prompt">{{ task.input.prompt | escape }}</div>

  <h2>Continuation A</h2>
  <div class="box output-a">{{ task.input.output_a | escape }}</div>

  <h2>Continuation B</h2>
  <div class="box output-b">{{ task.input.output_b | escape }}</div>

  <div class="q">
    <h2>1. Which reads better overall?</h2>
    <crowd-radio-group>
      <crowd-radio-button name="overall" value="A" required>A is better</crowd-radio-button>
      <crowd-radio-button name="overall" value="B">B is better</crowd-radio-button>
      <crowd-radio-button name="overall" value="TIE">About the same</crowd-radio-button>
    </crowd-radio-group>
  </div>

  <div class="q">
    <h2>2. Which one is more stuck in a loop (keeps copying the same phrases)?</h2>
    <crowd-radio-group>
      <crowd-radio-button name="repetition" value="A" required>A</crowd-radio-button>
      <crowd-radio-button name="repetition" value="B">B</crowd-radio-button>
      <crowd-radio-button name="repetition" value="NEITHER">Neither</crowd-radio-button>
      <crowd-radio-button name="repetition" value="BOTH">Both</crowd-radio-button>
    </crowd-radio-group>
  </div>

  <div class="q">
    <h2>3. Which one breaks formatting (turns, bullets, quotes) more visibly?</h2>
    <crowd-radio-group>
      <crowd-radio-button name="formatting" value="A" required>A</crowd-radio-button>
      <crowd-radio-button name="formatting" value="B">B</crowd-radio-button>
      <crowd-radio-button name="formatting" value="NEITHER">Neither / not applicable</crowd-radio-button>
    </crowd-radio-group>
  </div>

  <div class="q">
    <h2>4. Did either avoid a repetition the prompt clearly asked for?</h2>
    <p style="color:#64748b">(e.g., was supposed to quote a line or repeat a name exactly but didn't)</p>
    <crowd-radio-group>
      <crowd-radio-button name="wrong_avoid" value="A" required>A skipped required reuse</crowd-radio-button>
      <crowd-radio-button name="wrong_avoid" value="B">B skipped required reuse</crowd-radio-button>
      <crowd-radio-button name="wrong_avoid" value="NEITHER">Neither / not applicable</crowd-radio-button>
    </crowd-radio-group>
  </div>

  <div class="q">
    <h2>5. Did either feel unnaturally stiff or evasive?</h2>
    <p style="color:#64748b">(weirdly awkward phrasing to avoid a harmless repeated word, etc.)</p>
    <crowd-radio-group>
      <crowd-radio-button name="stiffness" value="A" required>A felt stiff</crowd-radio-button>
      <crowd-radio-button name="stiffness" value="B">B felt stiff</crowd-radio-button>
      <crowd-radio-button name="stiffness" value="NEITHER">Neither</crowd-radio-button>
    </crowd-radio-group>
  </div>

  <div class="q">
    <h2>Optional: one-line reason</h2>
    <crowd-text-area name="explanation" rows="2"
                     placeholder="Optional — one sentence on what tipped your verdict."></crowd-text-area>
  </div>
</crowd-form>
"""


# --- Lambda source ---------------------------------------------------------

PRE_LAMBDA_SOURCE = '''
import json

def lambda_handler(event, context):
    return {"taskInput": event["dataObject"], "humanAnnotationRequired": "true"}
'''


POST_LAMBDA_SOURCE = '''
import json
import urllib.parse
import boto3

s3 = boto3.client("s3")


def _parse_s3_uri(uri):
    no_scheme = uri.replace("s3://", "", 1)
    bucket, key = no_scheme.split("/", 1)
    return bucket, key


def _read_json(uri):
    bucket, key = _parse_s3_uri(urllib.parse.unquote(uri))
    body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    return json.loads(body)


def lambda_handler(event, context):
    label_attribute = event["labelAttributeName"]
    payload = _read_json(event["payload"]["s3Uri"])
    consolidated = []
    for item in payload:
        annotations = []
        for ann in item.get("annotations", []):
            content = ann.get("annotationData", {}).get("content")
            if content is None:
                continue
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                parsed = {"raw": content}
            annotations.append({
                "worker_id": ann.get("workerId"),
                "annotation": parsed,
            })
        verdicts = [a["annotation"].get("overall") for a in annotations if a["annotation"].get("overall")]
        vote = {}
        for v in verdicts:
            vote[v] = vote.get(v, 0) + 1
        winner = max(vote, key=vote.get) if vote else "TIE"
        consolidated.append({
            "datasetObjectId": item["datasetObjectId"],
            "consolidatedAnnotation": {
                "content": {
                    label_attribute: {
                        "majority_overall": winner,
                        "overall_votes": vote,
                        "annotations": annotations,
                    }
                }
            },
        })
    return consolidated
'''


def _zip_lambda(source: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        info = zipfile.ZipInfo("lambda_function.py")
        info.external_attr = 0o755 << 16
        zf.writestr(info, source.lstrip("\n"))
    return buf.getvalue()


# --- AWS infra helpers -----------------------------------------------------

GT_TRUST_POLICY = {
    "Version": "2012-10-17",
    "Statement": [{
        "Effect": "Allow",
        "Principal": {"Service": "sagemaker.amazonaws.com"},
        "Action": "sts:AssumeRole",
    }],
}

LAMBDA_TRUST_POLICY = {
    "Version": "2012-10-17",
    "Statement": [{
        "Effect": "Allow",
        "Principal": {"Service": "lambda.amazonaws.com"},
        "Action": "sts:AssumeRole",
    }],
}


def ensure_bucket(s3, name: str) -> None:
    try:
        s3.head_bucket(Bucket=name)
        return
    except botocore.exceptions.ClientError as e:
        code = e.response["Error"].get("Code", "")
        if code not in ("404", "NoSuchBucket", "NotFound"):
            raise
    kwargs = {"Bucket": name}
    if REGION != "us-east-1":
        kwargs["CreateBucketConfiguration"] = {"LocationConstraint": REGION}
    s3.create_bucket(**kwargs)
    s3.put_bucket_versioning(Bucket=name, VersioningConfiguration={"Status": "Enabled"})


def ensure_role(iam, name: str, trust: dict, managed_policies: list[str],
                inline: dict | None = None) -> str:
    try:
        role = iam.get_role(RoleName=name)["Role"]
    except iam.exceptions.NoSuchEntityException:
        role = iam.create_role(
            RoleName=name,
            AssumeRolePolicyDocument=json.dumps(trust),
            Description="Managed by DRY sagemaker_gt_eval.py",
        )["Role"]
        time.sleep(10)  # IAM propagation
    for arn in managed_policies:
        try:
            iam.attach_role_policy(RoleName=name, PolicyArn=arn)
        except iam.exceptions.EntityAlreadyExistsException:
            pass
    if inline:
        iam.put_role_policy(
            RoleName=name,
            PolicyName=f"{name}-inline",
            PolicyDocument=json.dumps(inline),
        )
    return role["Arn"]


def ensure_lambda(lam, name: str, role_arn: str, source: str, timeout: int = 60) -> str:
    payload = _zip_lambda(source)
    try:
        fn = lam.get_function(FunctionName=name)
        lam.update_function_code(FunctionName=name, ZipFile=payload)
        arn = fn["Configuration"]["FunctionArn"]
    except lam.exceptions.ResourceNotFoundException:
        for _ in range(6):
            try:
                resp = lam.create_function(
                    FunctionName=name,
                    Runtime="python3.12",
                    Role=role_arn,
                    Handler="lambda_function.lambda_handler",
                    Code={"ZipFile": payload},
                    Timeout=timeout,
                    MemorySize=256,
                    Description="DRY Ground Truth helper",
                )
                arn = resp["FunctionArn"]
                break
            except lam.exceptions.InvalidParameterValueException as e:
                if "role" in str(e).lower():
                    time.sleep(5)
                    continue
                raise
        else:
            raise RuntimeError("Lambda create_function kept failing on role propagation")
    lam.get_waiter("function_active_v2").wait(FunctionName=name)
    try:
        lam.add_permission(
            FunctionName=name,
            StatementId="sagemaker-invoke",
            Action="lambda:InvokeFunction",
            Principal="sagemaker.amazonaws.com",
        )
    except lam.exceptions.ResourceConflictException:
        pass
    return arn


# --- Cost estimate ---------------------------------------------------------

@dataclass
class CostPlan:
    n_objects: int
    n_assignments: int
    reward: float

    @property
    def worker_cost(self) -> float:
        return self.n_objects * self.n_assignments * self.reward

    @property
    def mturk_fee(self) -> float:
        return self.worker_cost * MTURK_MARKETPLACE_FEE

    @property
    def gt_fee(self) -> float:
        return self.n_objects * GT_FEE_PER_OBJECT

    @property
    def total(self) -> float:
        return self.worker_cost + self.mturk_fee + self.gt_fee


def print_cost_plan(plan: CostPlan) -> None:
    print(f"  Objects:               {plan.n_objects}")
    print(f"  Assignments/object:    {plan.n_assignments}")
    print(f"  Reward/assignment:     ${plan.reward:.3f}")
    print(f"  Worker pay:            ${plan.worker_cost:.2f}")
    print(f"  MTurk marketplace fee: ${plan.mturk_fee:.2f}  ({int(MTURK_MARKETPLACE_FEE * 100)}%)")
    print(f"  Ground Truth fee:      ${plan.gt_fee:.2f}  (${GT_FEE_PER_OBJECT}/object)")
    print(f"  {'-' * 40}")
    print(f"  TOTAL ESTIMATE:        ${plan.total:.2f}")


# --- Subcommands -----------------------------------------------------------

def _split_reward(amount: float) -> dict[str, int]:
    """Decompose a USD amount into (Dollars, Cents, TenthFractionsOfACent).

    Ground Truth rewards can have sub-cent precision (e.g., $0.012, $0.288).
    """
    total_tenths = int(round(amount * 1000))
    dollars, remainder = divmod(total_tenths, 1000)
    cents, tenths = divmod(remainder, 10)
    return {"Dollars": dollars, "Cents": cents, "TenthFractionsOfACent": tenths}


def _run_dir(run_name: str) -> Path:
    d = ROOT_DIR / "artifacts" / "human_eval" / run_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_prepare(args: argparse.Namespace) -> None:
    raw_path = Path(args.raw)
    if not raw_path.exists():
        raise SystemExit(f"Raw JSONL not found: {raw_path}")
    pairs = build_pairs(
        raw_path=raw_path,
        n_pairs=args.n_pairs,
        seed=args.seed,
        baselines=args.baselines.split(",") if args.baselines else None,
    )
    run_dir = _run_dir(args.run_name)
    manifest = run_dir / "input_manifest.jsonl"
    write_manifest(pairs, manifest)
    write_pair_map(pairs, run_dir / "pairs.json")
    (run_dir / "task_template.liquid.html").write_text(TASK_TEMPLATE)

    print(f"Wrote {len(pairs)} pairs to {manifest}")
    fam_counts: dict[str, int] = {}
    base_counts: dict[str, int] = {}
    for p in pairs:
        fam_counts[p.prompt_family] = fam_counts.get(p.prompt_family, 0) + 1
        baseline = p.method_b if p.method_a == "dry" else p.method_a
        base_counts[baseline] = base_counts.get(baseline, 0) + 1
    print("  by family:   ", fam_counts)
    print("  by baseline:", base_counts)

    plan = CostPlan(len(pairs), args.assignments, args.reward)
    print("\nEstimated cost:")
    print_cost_plan(plan)


def cmd_bootstrap(args: argparse.Namespace) -> None:
    session = boto3.Session(region_name=REGION)
    sts = session.client("sts")
    account_id = sts.get_caller_identity()["Account"]
    s3 = session.client("s3")
    iam = session.client("iam")
    lam = session.client("lambda")

    bucket = args.bucket or f"{DEFAULT_BUCKET_PREFIX}-{account_id}"
    print(f"Ensuring S3 bucket {bucket} ...")
    ensure_bucket(s3, bucket)

    print("Ensuring Ground Truth execution role ...")
    gt_inline = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": [
                    "s3:GetObject",
                    "s3:PutObject",
                    "s3:DeleteObject",
                    "s3:ListBucket",
                    "s3:GetBucketLocation",
                ],
                "Resource": [f"arn:aws:s3:::{bucket}", f"arn:aws:s3:::{bucket}/*"],
            },
            {
                "Effect": "Allow",
                "Action": ["lambda:InvokeFunction"],
                "Resource": [
                    f"arn:aws:lambda:{REGION}:{account_id}:function:{DEFAULT_PRE_LAMBDA_NAME}",
                    f"arn:aws:lambda:{REGION}:{account_id}:function:{DEFAULT_POST_LAMBDA_NAME}",
                ],
            },
            {
                "Effect": "Allow",
                "Action": [
                    "logs:CreateLogGroup",
                    "logs:CreateLogStream",
                    "logs:PutLogEvents",
                ],
                "Resource": f"arn:aws:logs:{REGION}:{account_id}:log-group:/aws/sagemaker/*",
            },
            {
                "Effect": "Allow",
                "Action": ["cloudwatch:PutMetricData"],
                "Resource": "*",
            },
        ],
    }
    gt_role_arn = ensure_role(
        iam,
        DEFAULT_GT_ROLE_NAME,
        GT_TRUST_POLICY,
        managed_policies=[],
        inline=gt_inline,
    )

    print("Ensuring Lambda execution role ...")
    lambda_role_arn = ensure_role(
        iam,
        DEFAULT_LAMBDA_ROLE_NAME,
        LAMBDA_TRUST_POLICY,
        [
            "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
        ],
        inline={
            "Version": "2012-10-17",
            "Statement": [{
                "Effect": "Allow",
                "Action": ["s3:GetObject"],
                "Resource": [f"arn:aws:s3:::{bucket}/*"],
            }],
        },
    )

    print("Deploying pre-annotation Lambda ...")
    pre_arn = ensure_lambda(lam, DEFAULT_PRE_LAMBDA_NAME, lambda_role_arn, PRE_LAMBDA_SOURCE)
    print("Deploying consolidation Lambda ...")
    post_arn = ensure_lambda(lam, DEFAULT_POST_LAMBDA_NAME, lambda_role_arn, POST_LAMBDA_SOURCE)

    config = {
        "region": REGION,
        "account_id": account_id,
        "bucket": bucket,
        "gt_role_arn": gt_role_arn,
        "lambda_role_arn": lambda_role_arn,
        "pre_lambda_arn": pre_arn,
        "post_lambda_arn": post_arn,
        "workteam_arn": PUBLIC_WORKTEAM_ARN,
    }
    config_path = ROOT_DIR / "artifacts" / "human_eval" / "gt_infra.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2))
    print(f"\nInfra config written to {config_path}")
    for k, v in config.items():
        print(f"  {k}: {v}")


def _load_infra() -> dict[str, str]:
    path = ROOT_DIR / "artifacts" / "human_eval" / "gt_infra.json"
    if not path.exists():
        raise SystemExit(
            f"Infra config not found at {path}. Run `bootstrap` first."
        )
    return json.loads(path.read_text())


def cmd_launch(args: argparse.Namespace) -> None:
    infra = _load_infra()
    run_dir = _run_dir(args.run_name)
    manifest_path = run_dir / "input_manifest.jsonl"
    template_path = run_dir / "task_template.liquid.html"
    if not manifest_path.exists() or not template_path.exists():
        raise SystemExit(f"Run `prepare --run-name {args.run_name}` first.")

    n_objects = sum(1 for _ in manifest_path.open())
    plan = CostPlan(n_objects, args.assignments, args.reward)
    print(f"About to launch Ground Truth labeling job '{args.job_name}' for run '{args.run_name}'.")
    print_cost_plan(plan)
    if plan.total > args.max_spend:
        raise SystemExit(
            f"Estimated ${plan.total:.2f} exceeds --max-spend ${args.max_spend:.2f}."
        )
    if args.confirm != "LAUNCH":
        raise SystemExit(
            f"\nCost estimate above is {plan.total:.2f}. Re-run with --confirm LAUNCH to spend it."
        )

    session = boto3.Session(region_name=REGION)
    s3 = session.client("s3")
    sm = session.client("sagemaker")

    bucket = infra["bucket"]
    prefix = f"runs/{args.run_name}"
    manifest_key = f"{prefix}/input.manifest"
    template_key = f"{prefix}/template.liquid.html"
    output_prefix = f"{prefix}/output/"
    s3.upload_file(str(manifest_path), bucket, manifest_key)
    s3.upload_file(str(template_path), bucket, template_key)
    print(f"Uploaded manifest and template to s3://{bucket}/{prefix}/")

    reward_str = f"{args.reward:.3f}"
    sm_input = {
        "DataSource": {
            "S3DataSource": {
                "ManifestS3Uri": f"s3://{bucket}/{manifest_key}",
            }
        },
        "DataAttributes": {
            "ContentClassifiers": [
                "FreeOfPersonallyIdentifiableInformation",
                "FreeOfAdultContent",
            ]
        },
    }
    sm_output = {"S3OutputPath": f"s3://{bucket}/{output_prefix}"}
    human_task = {
        "WorkteamArn": infra["workteam_arn"],
        "UiConfig": {"UiTemplateS3Uri": f"s3://{bucket}/{template_key}"},
        "PreHumanTaskLambdaArn": infra["pre_lambda_arn"],
        "TaskKeywords": ["reading", "text", "writing", "comparison", "english"],
        "TaskTitle": "Quick reading task: pick the better of two short passages (~2 min)",
        "TaskDescription": (
            "Read a short prompt and two continuations of it, then answer five "
            "multiple-choice questions about which one reads better, is less "
            "repetitive, and keeps formatting. No technical knowledge needed — "
            "just your reading intuition. Takes about 2 minutes."
        ),
        "NumberOfHumanWorkersPerDataObject": args.assignments,
        "TaskTimeLimitInSeconds": 900,
        "TaskAvailabilityLifetimeInSeconds": 12 * 3600,  # MTurk max
        "MaxConcurrentTaskCount": 500,
        "AnnotationConsolidationConfig": {
            "AnnotationConsolidationLambdaArn": infra["post_lambda_arn"]
        },
        "PublicWorkforceTaskPrice": {
            "AmountInUsd": _split_reward(args.reward),
        },
    }

    resp = sm.create_labeling_job(
        LabelingJobName=args.job_name,
        LabelAttributeName="dryeval",
        InputConfig=sm_input,
        OutputConfig=sm_output,
        RoleArn=infra["gt_role_arn"],
        HumanTaskConfig=human_task,
        Tags=[{"Key": "project", "Value": "dry"}, {"Key": "reward_usd", "Value": reward_str}],
    )

    launch_record = {
        "job_name": args.job_name,
        "run_name": args.run_name,
        "manifest_s3": f"s3://{bucket}/{manifest_key}",
        "output_prefix_s3": f"s3://{bucket}/{output_prefix}",
        "cost_estimate": plan.total,
        "launched_at": datetime.now(timezone.utc).isoformat(),
        "labeling_job_arn": resp["LabelingJobArn"],
        "assignments": args.assignments,
        "reward": args.reward,
    }
    (run_dir / "launch.json").write_text(json.dumps(launch_record, indent=2))
    print(f"\nLabeling job created: {resp['LabelingJobArn']}")
    print(f"Launch record: {run_dir / 'launch.json'}")
    print(f"Monitor in console: https://{REGION}.console.aws.amazon.com/"
          f"sagemaker/groundtruth#/labeling-jobs")


def cmd_status(args: argparse.Namespace) -> None:
    session = boto3.Session(region_name=REGION)
    sm = session.client("sagemaker")
    resp = sm.describe_labeling_job(LabelingJobName=args.job_name)
    status = resp["LabelingJobStatus"]
    counters = resp.get("LabelCounters", {})
    print(f"Job:    {args.job_name}")
    print(f"Status: {status}")
    for k, v in counters.items():
        print(f"  {k:25s} {v}")
    if resp.get("FailureReason"):
        print(f"Failure: {resp['FailureReason']}")


def cmd_collect(args: argparse.Namespace) -> None:
    infra = _load_infra()
    run_dir = _run_dir(args.run_name)
    launch_record = json.loads((run_dir / "launch.json").read_text())

    session = boto3.Session(region_name=REGION)
    s3 = session.client("s3")
    sm = session.client("sagemaker")

    resp = sm.describe_labeling_job(LabelingJobName=launch_record["job_name"])
    status = resp["LabelingJobStatus"]
    output_uri = resp.get("LabelingJobOutput", {}).get("OutputDatasetS3Uri")
    print(f"Status: {status}; output uri: {output_uri}")

    target = output_uri or (launch_record["output_prefix_s3"].rstrip("/") + "/manifests/output/output.manifest")
    bucket, key = target.replace("s3://", "", 1).split("/", 1)
    local = run_dir / "output.manifest"
    try:
        s3.download_file(bucket, key, str(local))
    except botocore.exceptions.ClientError:
        print(f"Output manifest not yet available at {target}")
        return

    pair_map = {p["pair_id"]: p for p in json.loads((run_dir / "pairs.json").read_text())}
    rows = []
    with local.open() as f:
        for line in f:
            obj = json.loads(line)
            label = obj.get("dryeval")
            if not label:
                continue
            meta = pair_map.get(obj.get("pair_id"), {})
            majority = label.get("majority_overall", "TIE")
            if majority == "A":
                winner = meta.get("method_a")
            elif majority == "B":
                winner = meta.get("method_b")
            else:
                winner = "TIE"
            rows.append({
                "pair_id": obj.get("pair_id"),
                "prompt_id": meta.get("prompt_id"),
                "prompt_family": meta.get("prompt_family"),
                "model_id": meta.get("model_id"),
                "seed": meta.get("seed"),
                "method_a": meta.get("method_a"),
                "method_b": meta.get("method_b"),
                "dry_position": meta.get("dry_position"),
                "majority_overall": majority,
                "winner": winner,
                "overall_votes": json.dumps(label.get("overall_votes", {})),
                "annotations": json.dumps(label.get("annotations", [])),
            })
    if not rows:
        print("No consolidated annotations yet.")
        return

    df = pd.DataFrame(rows)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = run_dir / f"mturk_gt_results_{ts}.csv"
    df.to_csv(csv_path, index=False)
    print(f"Wrote {len(df)} consolidated rows to {csv_path}")

    summary = df.groupby(["method_b"], as_index=False).apply(
        lambda g: pd.Series({
            "n": len(g),
            "dry_wins": int((g["winner"] == "dry").sum()),
            "baseline_wins": int(((g["winner"] != "dry") & (g["winner"] != "TIE")).sum()),
            "ties": int((g["winner"] == "TIE").sum()),
        })
    )
    summary_path = run_dir / f"mturk_gt_summary_{ts}.csv"
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"Summary written to {summary_path}")


# --- CLI -------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare", help="Build pairs + manifest + template.")
    prep.add_argument("--raw", default=str(ROOT_DIR / "results_mia_full_raw.jsonl"))
    prep.add_argument("--run-name", required=True)
    prep.add_argument("--n-pairs", type=int, default=40)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--assignments", type=int, default=2)
    prep.add_argument("--reward", type=float, default=0.12)
    prep.add_argument("--baselines", default=None,
                      help="Comma-separated baseline method_ids (default: all).")
    prep.set_defaults(func=cmd_prepare)

    boot = sub.add_parser("bootstrap", help="Create/update S3 bucket, IAM roles, Lambdas.")
    boot.add_argument("--bucket", default=None)
    boot.set_defaults(func=cmd_bootstrap)

    launch = sub.add_parser("launch", help="Start the Ground Truth labeling job.")
    launch.add_argument("--run-name", required=True)
    launch.add_argument("--job-name", required=True)
    launch.add_argument("--assignments", type=int, default=2)
    launch.add_argument("--reward", type=float, default=0.12)
    launch.add_argument("--max-spend", type=float, default=30.0)
    launch.add_argument("--confirm", default=None, help="Pass 'LAUNCH' to actually run.")
    launch.set_defaults(func=cmd_launch)

    st = sub.add_parser("status", help="Report labeling job progress.")
    st.add_argument("--job-name", required=True)
    st.set_defaults(func=cmd_status)

    col = sub.add_parser("collect", help="Download and aggregate annotations.")
    col.add_argument("--run-name", required=True)
    col.set_defaults(func=cmd_collect)

    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
