"""
Amazon Mechanical Turk human evaluation script.

Creates HITs for pairwise preference judgments between DRY and baseline methods.
Implements the annotation protocol from experiments/human_eval_rubric.md.

Prerequisites:
    pip install boto3
    AWS credentials configured (aws configure)

Usage:
    # Create HITs (sandbox mode for testing)
    uv run python src/mturk_eval.py create --sandbox results_mia_full_metrics.csv

    # Create HITs (production)
    uv run python src/mturk_eval.py create results_mia_full_metrics.csv

    # Check status
    uv run python src/mturk_eval.py status

    # Collect results
    uv run python src/mturk_eval.py collect
"""

import sys
import os
import json
import argparse
import random
import pandas as pd
from pathlib import Path
from datetime import datetime

try:
    import boto3
except ImportError:
    os.system(f"{sys.executable} -m pip install boto3")
    import boto3


# ── HIT Template ───────────────────────────────────────────────────────────

HIT_HTML = """
<HTMLQuestion xmlns="http://mechanicalturk.amazonaws.com/AWSMechanicalTurkDataSchemas/2011-11-11/HTMLQuestion.xsd">
<HTMLContent><![CDATA[
<!DOCTYPE html>
<html>
<head>
<style>
body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
       max-width: 900px; margin: 0 auto; padding: 20px; line-height: 1.5; }
.prompt { background: #f0f4f8; padding: 16px; border-radius: 8px; margin: 16px 0;
          border-left: 4px solid #3182ce; }
.output { background: #fff; border: 1px solid #e2e8f0; padding: 16px; border-radius: 8px;
          margin: 8px 0; white-space: pre-wrap; font-family: monospace; font-size: 13px;
          max-height: 400px; overflow-y: auto; }
.output-label { font-weight: 700; font-size: 15px; margin-top: 16px; }
.criteria { background: #fffbeb; padding: 12px 16px; border-radius: 8px; margin: 16px 0;
            border-left: 4px solid #d69e2e; }
.criteria li { margin: 4px 0; }
.verdict { margin: 24px 0; padding: 20px; background: #f7fafc; border-radius: 8px;
           border: 2px solid #e2e8f0; }
.verdict label { display: block; padding: 8px 12px; margin: 4px 0; border-radius: 4px;
                 cursor: pointer; }
.verdict label:hover { background: #edf2f7; }
.verdict input[type=radio] { margin-right: 8px; }
textarea { width: 100%; min-height: 60px; padding: 8px; border: 1px solid #e2e8f0;
           border-radius: 4px; font-family: inherit; }
h1 { color: #2d3748; }
h2 { color: #4a5568; border-bottom: 1px solid #e2e8f0; padding-bottom: 8px; }
</style>
</head>
<body>
<h1>Text Quality Comparison</h1>
<p>Read the prompt below, then compare the two model outputs. Choose which output is better overall.</p>

<div class="criteria">
<strong>Evaluation Criteria:</strong>
<ul>
<li><strong>Coherence:</strong> Does the text flow naturally and make sense?</li>
<li><strong>Relevance:</strong> Does it address the prompt appropriately?</li>
<li><strong>Repetitiveness:</strong> Is it free from unnecessary, stuck-in-a-loop repetition? (Mild, natural repetition like speaker labels is fine.)</li>
<li><strong>Diversity:</strong> Does it use varied vocabulary and sentence structures?</li>
<li><strong>Fluency:</strong> Is it grammatically correct and natural-sounding?</li>
</ul>
</div>

<h2>Prompt</h2>
<div class="prompt">${prompt_text}</div>

<h2>Output A</h2>
<div class="output">${output_a}</div>

<h2>Output B</h2>
<div class="output">${output_b}</div>

<div class="verdict">
<h2>Your Verdict</h2>
<form name="mturk_form" method="post" id="mturk_form"
      action="https://www.mturk.com/mturk/externalSubmit">

<input type="hidden" name="assignmentId" id="assignmentId" value="">

<p><strong>Which output is better overall?</strong></p>
<label><input type="radio" name="verdict" value="A" required> <strong>Output A</strong> is clearly better</label>
<label><input type="radio" name="verdict" value="B"> <strong>Output B</strong> is clearly better</label>
<label><input type="radio" name="verdict" value="TIE"> They are <strong>roughly equal</strong> in quality</label>

<p style="margin-top: 16px;"><strong>Brief explanation (optional but appreciated):</strong></p>
<textarea name="explanation" placeholder="What made you choose this verdict?"></textarea>

<p style="margin-top: 16px;"><strong>Did either output contain obvious stuck-in-a-loop repetition?</strong></p>
<label><input type="radio" name="repetition" value="neither" required> Neither</label>
<label><input type="radio" name="repetition" value="A"> Output A had repetition issues</label>
<label><input type="radio" name="repetition" value="B"> Output B had repetition issues</label>
<label><input type="radio" name="repetition" value="both"> Both had repetition issues</label>

<input type="hidden" name="pair_id" value="${pair_id}">
<input type="hidden" name="position" value="${position}">

<p><input type="submit" value="Submit" style="padding: 10px 32px; font-size: 16px;
          background: #3182ce; color: white; border: none; border-radius: 4px; cursor: pointer;"></p>
</form>
</div>

<script>
// Auto-fill assignmentId from URL
var params = new URLSearchParams(window.location.search);
document.getElementById('assignmentId').value = params.get('assignmentId') || '';
if (params.get('assignmentId') === 'ASSIGNMENT_ID_NOT_AVAILABLE') {
    document.querySelector('input[type=submit]').disabled = true;
    document.querySelector('input[type=submit]').value = 'Accept HIT to submit';
}
</script>
</body>
</html>
]]></HTMLContent>
<FrameHeight>900</FrameHeight>
</HTMLQuestion>
"""


# ── HIT Management ─────────────────────────────────────────────────────────

def create_mturk_client(sandbox=False):
    endpoint = (
        "https://mturk-requester-sandbox.us-east-1.amazonaws.com"
        if sandbox else
        "https://mturk-requester.us-east-1.amazonaws.com"
    )
    return boto3.client("mturk", region_name="us-east-1", endpoint_url=endpoint)


def create_hits(csv_path: str, sandbox: bool = True, n_per_comparison: int = 50,
                n_assignments: int = 3):
    """Create MTurk HITs from generation results."""
    from llm_judge import load_paired_results, create_comparison_pairs

    print(f"Loading results from {csv_path}...")
    df = load_paired_results(csv_path)

    print("Creating comparison pairs...")
    pairs = create_comparison_pairs(df, n_per_comparison=n_per_comparison)
    print(f"  {len(pairs)} pairs")

    rng = random.Random(42)

    # Prepare HITs (each pair judged once, with random position)
    hits_data = []
    for i, pair in enumerate(pairs):
        # Randomize which is A/B
        dry_first = rng.random() < 0.5
        if dry_first:
            output_a = pair["text_dry"][:3000]
            output_b = pair["text_baseline"][:3000]
            position = "dry_first"
        else:
            output_a = pair["text_baseline"][:3000]
            output_b = pair["text_dry"][:3000]
            position = "baseline_first"

        pair_id = f"{pair['prompt_id']}_{pair['model_id']}_{pair['method_b']}_{pair['seed']}"

        hits_data.append({
            "pair_id": pair_id,
            "prompt_text": pair["prompt_id"],
            "output_a": output_a,
            "output_b": output_b,
            "position": position,
            "method_a": "dry" if dry_first else pair["method_b"],
            "method_b": pair["method_b"] if dry_first else "dry",
            "model_id": pair["model_id"],
            "prompt_family": pair.get("prompt_family", "unknown"),
        })

    # Save HIT mapping (needed to decode results)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mapping_path = Path(csv_path).parent / f"mturk_mapping_{timestamp}.json"
    with open(mapping_path, "w") as f:
        json.dump(hits_data, f, indent=2)
    print(f"HIT mapping: {mapping_path}")

    # Create HITs on MTurk
    mode = "SANDBOX" if sandbox else "PRODUCTION"
    print(f"\nCreating {len(hits_data)} HITs on MTurk ({mode})...")

    client = create_mturk_client(sandbox=sandbox)

    # Check balance
    balance = client.get_account_balance()
    print(f"  Account balance: {balance['AvailableBalance']}")

    hit_ids = []
    for hit_data in hits_data:
        question = HIT_HTML.replace("${prompt_text}", _escape_html(hit_data["prompt_text"]))
        question = question.replace("${output_a}", _escape_html(hit_data["output_a"]))
        question = question.replace("${output_b}", _escape_html(hit_data["output_b"]))
        question = question.replace("${pair_id}", hit_data["pair_id"])
        question = question.replace("${position}", hit_data["position"])

        try:
            response = client.create_hit(
                Title="Compare Two AI Text Outputs (Quality Judgment)",
                Description="Read a prompt and two AI-generated text outputs. "
                            "Judge which output is better based on coherence, "
                            "relevance, repetitiveness, diversity, and fluency.",
                Keywords="text quality, AI, comparison, writing, evaluation",
                Reward="0.15",
                MaxAssignments=n_assignments,
                LifetimeInSeconds=7 * 24 * 3600,  # 7 days
                AssignmentDurationInSeconds=600,    # 10 minutes
                AutoApprovalDelayInSeconds=3 * 24 * 3600,  # 3 days
                Question=question,
                QualificationRequirements=[
                    {
                        "QualificationTypeId": "00000000000000000040",  # >95% approval
                        "Comparator": "GreaterThanOrEqualTo",
                        "IntegerValues": [95],
                    },
                    {
                        "QualificationTypeId": "00000000000000000071",  # US locale
                        "Comparator": "EqualTo",
                        "LocaleValues": [{"Country": "US"}],
                    },
                ],
            )
            hit_id = response["HIT"]["HITId"]
            hit_ids.append(hit_id)
        except Exception as e:
            print(f"  Error creating HIT: {e}")
            hit_ids.append(None)

    # Save HIT IDs
    ids_path = Path(csv_path).parent / f"mturk_hit_ids_{timestamp}.json"
    with open(ids_path, "w") as f:
        json.dump({"hit_ids": hit_ids, "mapping_path": str(mapping_path),
                    "sandbox": sandbox, "timestamp": timestamp}, f, indent=2)
    print(f"\n{len([h for h in hit_ids if h])} HITs created successfully")
    print(f"HIT IDs: {ids_path}")

    if sandbox:
        print(f"\nView in sandbox: https://workersandbox.mturk.com/")
    else:
        print(f"\nView in production: https://worker.mturk.com/")

    return hit_ids


def collect_results(hit_ids_path: str):
    """Collect completed HIT results and compute win rates."""
    with open(hit_ids_path) as f:
        meta = json.load(f)

    client = create_mturk_client(sandbox=meta.get("sandbox", True))

    # Load mapping
    with open(meta["mapping_path"]) as f:
        mapping = json.load(f)
    mapping_dict = {h["pair_id"]: h for h in mapping}

    results = []
    for hit_id in meta["hit_ids"]:
        if not hit_id:
            continue

        try:
            assignments = client.list_assignments_for_hit(
                HITId=hit_id, AssignmentStatuses=["Submitted", "Approved"])

            for assignment in assignments.get("Assignments", []):
                # Parse XML answer
                answer_xml = assignment["Answer"]
                answers = _parse_mturk_answer(answer_xml)

                pair_id = answers.get("pair_id", "")
                position = answers.get("position", "")
                verdict = answers.get("verdict", "")
                explanation = answers.get("explanation", "")
                repetition = answers.get("repetition", "")

                pair_info = mapping_dict.get(pair_id, {})

                # Decode verdict
                if verdict == "A":
                    winner = pair_info.get("method_a", "unknown")
                elif verdict == "B":
                    winner = pair_info.get("method_b", "unknown")
                else:
                    winner = "TIE"

                results.append({
                    "hit_id": hit_id,
                    "assignment_id": assignment["AssignmentId"],
                    "worker_id": assignment["WorkerId"],
                    "pair_id": pair_id,
                    "position": position,
                    "verdict": verdict,
                    "winner": winner,
                    "explanation": explanation,
                    "repetition_flag": repetition,
                    "model_id": pair_info.get("model_id"),
                    "prompt_family": pair_info.get("prompt_family"),
                    "method_a": pair_info.get("method_a"),
                    "method_b": pair_info.get("method_b"),
                })
        except Exception as e:
            print(f"Error collecting HIT {hit_id}: {e}")

    if not results:
        print("No results collected yet.")
        return

    df = pd.DataFrame(results)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = Path(hit_ids_path).parent / f"mturk_results_{timestamp}.csv"
    df.to_csv(out_path, index=False)
    print(f"Collected {len(df)} judgments -> {out_path}")

    # Summary
    dry_wins = sum(df["winner"] == "dry")
    ties = sum(df["winner"] == "TIE")
    baseline_wins = len(df) - dry_wins - ties
    print(f"\nDRY wins: {dry_wins} ({dry_wins/len(df):.1%})")
    print(f"Ties: {ties} ({ties/len(df):.1%})")
    print(f"Baseline wins: {baseline_wins} ({baseline_wins/len(df):.1%})")

    return df


def _escape_html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _parse_mturk_answer(xml_str: str) -> dict:
    """Simple XML parser for MTurk answers."""
    import xml.etree.ElementTree as ET
    answers = {}
    try:
        root = ET.fromstring(xml_str)
        ns = {"mt": "http://mechanicalturk.amazonaws.com/AWSMechanicalTurkDataSchemas/2005-10-01/QuestionFormAnswers.xsd"}
        for answer in root.findall(".//mt:Answer", ns):
            qid = answer.find("mt:QuestionIdentifier", ns)
            val = answer.find("mt:FreeText", ns)
            if qid is not None and val is not None:
                answers[qid.text] = val.text or ""
    except Exception:
        pass
    return answers


def main():
    parser = argparse.ArgumentParser(description="MTurk human evaluation for DRY")
    parser.add_argument("action", choices=["create", "status", "collect"])
    parser.add_argument("csv_or_ids", nargs="?", help="Results CSV or HIT IDs JSON")
    parser.add_argument("--sandbox", action="store_true", default=False,
                        help="Use MTurk sandbox")
    parser.add_argument("--n-per", type=int, default=50,
                        help="Pairs per comparison")
    parser.add_argument("--n-assignments", type=int, default=3,
                        help="Workers per HIT")
    args = parser.parse_args()

    if args.action == "create":
        if not args.csv_or_ids:
            print("Provide results CSV path")
            sys.exit(1)
        create_hits(args.csv_or_ids, sandbox=args.sandbox,
                    n_per_comparison=args.n_per, n_assignments=args.n_assignments)
    elif args.action == "collect":
        if not args.csv_or_ids:
            candidates = list(Path(".").glob("mturk_hit_ids_*.json"))
            if not candidates:
                print("Provide HIT IDs JSON path")
                sys.exit(1)
            args.csv_or_ids = str(candidates[-1])
        collect_results(args.csv_or_ids)
    elif args.action == "status":
        if not args.csv_or_ids:
            candidates = list(Path(".").glob("mturk_hit_ids_*.json"))
            if not candidates:
                print("No HIT IDs found")
                sys.exit(1)
            args.csv_or_ids = str(candidates[-1])
        with open(args.csv_or_ids) as f:
            meta = json.load(f)
        client = create_mturk_client(sandbox=meta.get("sandbox", True))
        completed = 0
        for hit_id in meta["hit_ids"]:
            if hit_id:
                hit = client.get_hit(HITId=hit_id)["HIT"]
                if hit["NumberOfAssignmentsCompleted"] > 0:
                    completed += 1
        print(f"{completed}/{len(meta['hit_ids'])} HITs have responses")


if __name__ == "__main__":
    main()
