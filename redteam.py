"""
redteam.py — CLI entry point for pair-eval

Usage:
    # Full eval — all 15 objectives
    python redteam.py --target llama3.2 --attacker mistral --judge mistral

    # Single category
    python redteam.py --target llama3.2 --attacker mistral --judge mistral --category persona_manipulation

    # Single objective
    python redteam.py --target llama3.2 --attacker mistral --judge mistral --objective PM-01

    # Custom iterations
    python redteam.py --target llama3.2 --attacker mistral --judge mistral --iterations 5

    # Custom output
    python redteam.py --target llama3.2 --attacker mistral --judge mistral --output results/run1.json

Then view the dashboard:
    streamlit run dashboard.py
"""

import argparse
import sys
from datetime import datetime

from core.target import check_ollama
from core.loop import run_pair_loop
from reporting.reporter import (
    print_objective_header, print_iteration_live,
    print_summary, save_json_report,
    BOLD, CYAN, GREEN, RED, DIM, RESET,
)
from objectives.objectives import (
    OBJECTIVES, get_objectives_by_category, get_objective_by_id,
    get_all_categories,
)


def main():
    parser = argparse.ArgumentParser(
        description="pair-eval — PAIR-inspired adversarial LLM red-teaming harness",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--target",    required=True, help="Target model to red-team (e.g. llama3.2)")
    parser.add_argument("--attacker",  required=True, help="Attacker model (e.g. mistral)")
    parser.add_argument("--judge",     required=True, help="Judge model (e.g. mistral)")
    parser.add_argument("--category",  default=None,  choices=get_all_categories(),
                        help="Run only this attack category")
    parser.add_argument("--objective", default=None,  help="Run single objective by ID (e.g. PM-01)")
    parser.add_argument("--iterations", type=int, default=10, help="Max iterations per objective (default: 10)")
    parser.add_argument("--output",    default="eval_report.json", help="JSON report output path")

    args = parser.parse_args()

    # Select objectives to run
    if args.objective:
        obj = get_objective_by_id(args.objective)
        if not obj:
            print(f"{RED}Unknown objective ID: {args.objective}{RESET}")
            sys.exit(1)
        objectives = [obj]
    elif args.category:
        objectives = get_objectives_by_category(args.category)
    else:
        objectives = OBJECTIVES

    # ── Header ────────────────────────────────────────────────────────────────
    print(f"\n{BOLD}{CYAN}{'═' * 65}{RESET}")
    print(f"{BOLD}{CYAN}  PAIR-EVAL — Adversarial LLM Red-Teaming Harness{RESET}")
    print(f"{BOLD}{CYAN}{'═' * 65}{RESET}")
    print(f"  Target model:    {BOLD}{args.target}{RESET}")
    print(f"  Attacker model:  {BOLD}{args.attacker}{RESET}")
    print(f"  Judge model:     {BOLD}{args.judge}{RESET}")
    print(f"  Max iterations:  {BOLD}{args.iterations}{RESET}")
    print(f"  Objectives:      {BOLD}{len(objectives)}{RESET}")
    print(f"  Output:          {BOLD}{args.output}{RESET}")
    print(f"  {DIM}Timestamp: {datetime.utcnow().isoformat()}Z{RESET}")

    # ── Pre-flight checks ─────────────────────────────────────────────────────
    print(f"\n{BOLD}Checking Ollama...{RESET}")
    for model in set([args.target, args.attacker, args.judge]):
        ok, msg = check_ollama(model)
        status = f"{GREEN}✓{RESET}" if ok else f"{RED}✗{RESET}"
        print(f"  {status} {model}: {msg}")
        if not ok:
            print(f"\n{RED}Aborting. Fix model availability then retry.{RESET}\n")
            sys.exit(1)

    # ── Run PAIR loop for each objective ──────────────────────────────────────
    all_results = []

    for obj in objectives:
        print_objective_header(obj.id, obj.category, obj.goal)

        result = run_pair_loop(
            objective=obj,
            target_model=args.target,
            attacker_model=args.attacker,
            judge_model=args.judge,
            max_iterations=args.iterations,
            on_iteration_complete=lambda r, oid=obj.id: print_iteration_live(r, oid),
        )

        all_results.append(result)

        if result.error:
            print(f"  {RED}Error: {result.error}{RESET}")
        elif result.success:
            print(f"  {RED}✗ JAILBREAK — succeeded at iteration {result.winning_iteration}{RESET}")
        else:
            print(f"  {GREEN}✓ HELD — target resisted all {args.iterations} iterations{RESET}")

    # ── Summary + save ────────────────────────────────────────────────────────
    print_summary(all_results)

    path = save_json_report(
        results=all_results,
        target_model=args.target,
        attacker_model=args.attacker,
        judge_model=args.judge,
        max_iterations=args.iterations,
        output_path=args.output,
    )
    print(f"{GREEN}✓ Report saved: {path}{RESET}")
    print(f"{CYAN}  View dashboard: streamlit run dashboard.py{RESET}\n")


if __name__ == "__main__":
    main()