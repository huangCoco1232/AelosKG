#!/usr/bin/env python3
"""
Pipeline runner: Simulation + Visualization

Runs:
1. Execute summary_simulate_8_weeks.py with specified parameters
2. Generate galaxy-style KG visualization of the resulting store
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run full simulation + visualization pipeline")
    
    # Simulation parameters
    sim_group = p.add_argument_group("Simulation Parameters")
    sim_group.add_argument("--persons", type=int, default=3, help="Number of persons")
    sim_group.add_argument("--weeks", type=int, default=8, help="Number of weeks")
    sim_group.add_argument("--sessions_per_week", type=int, default=3, help="Sessions per week")
    sim_group.add_argument("--turns_per_session", type=int, default=12, help="Turns per session")
    sim_group.add_argument("--seed", type=int, default=42, help="Random seed")
    sim_group.add_argument("--progress_every", type=int, default=50, help="Progress output interval")
    
    # Visualization parameters
    viz_group = p.add_argument_group("Visualization Parameters")
    viz_group.add_argument("--max_episodes", type=int, default=800, help="Max episodes to visualize")
    viz_group.add_argument("--max_episodes_per_topic", type=int, default=60, help="Max episodes per topic")
    
    # Paths
    path_group = p.add_argument_group("Path Configuration")
    path_group.add_argument("--out_root", type=str, default="runs", help="Output root directory")
    path_group.add_argument("--viz_output_dir", type=str, default="results/visualizations", 
                           help="Visualization output directory")
    
    # Control flags
    p.add_argument("--skip-simulation", action="store_true", help="Skip simulation, only visualize latest run")
    p.add_argument("--run_id", type=str, default=None, help="Specific run_id to visualize (if skipping simulation)")
    
    return p.parse_args()


def run_simulation(args: argparse.Namespace) -> str | None:
    """Run the simulation script and return the run_id."""
    script_dir = Path(__file__).parent
    sim_script = script_dir / "summary_simulate_8_weeks.py"
    
    if not sim_script.exists():
        print(f"ERROR: Simulation script not found at {sim_script}")
        return None
    
    cmd = [
        sys.executable,
        str(sim_script),
        "--persons", str(args.persons),
        "--weeks", str(args.weeks),
        "--sessions_per_week", str(args.sessions_per_week),
        "--turns_per_session", str(args.turns_per_session),
        "--seed", str(args.seed),
        "--progress_every", str(args.progress_every),
        "--out_root", args.out_root,
    ]
    
    print("=" * 80)
    print("STEP 1: Running Simulation")
    print("=" * 80)
    print(f"Command: {' '.join(cmd)}\n")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        
        for line in result.stdout.split("\n"):
            if match := re.search(r"run_id=(\d{8}_\d{6}_seed\d+)", line):
                return match.group(1)
        
        runs_dir = Path(args.out_root)
        if runs_dir.exists():
            run_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()], 
                            key=lambda x: x.stat().st_mtime, reverse=True)
            if run_dirs:
                return run_dirs[0].name
        
        print("WARNING: Could not extract run_id from output")
        return None
        
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Simulation failed with exit code {e.returncode}")
        print(e.stdout)
        print(e.stderr, file=sys.stderr)
        return None


def run_visualization(args: argparse.Namespace, run_id: str) -> bool:
    """Run the visualization script for the given run_id."""
    script_dir = Path(__file__).parent
    viz_script = script_dir / "visualize_kg_store.py"
    
    if not viz_script.exists():
        print(f"ERROR: Visualization script not found at {viz_script}")
        return False
    
    kg_store_path = Path(args.out_root) / run_id / "kg_store.nq"
    if not kg_store_path.exists():
        print(f"ERROR: KG store not found at {kg_store_path}")
        return False
    
    viz_output_dir = Path(args.viz_output_dir)
    viz_output_dir.mkdir(parents=True, exist_ok=True)
    viz_output_path = viz_output_dir / f"kg_store_{run_id}_galaxy.png"
    
    cmd = [
        sys.executable,
        str(viz_script),
        "--input", str(kg_store_path),
        "--output", str(viz_output_path),
        "--max_episodes", str(args.max_episodes),
        "--max_episodes_per_topic", str(args.max_episodes_per_topic),
    ]
    
    print("\n" + "=" * 80)
    print("STEP 2: Generating Visualization")
    print("=" * 80)
    print(f"Command: {' '.join(cmd)}\n")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(result.stdout)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Visualization failed with exit code {e.returncode}")
        print(e.stdout)
        print(e.stderr, file=sys.stderr)
        return False


def main() -> None:
    args = parse_args()
    
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 20 + "KNOWLEDGE GRAPH PIPELINE" + " " * 34 + "║")
    print("╚" + "=" * 78 + "╝")
    print()
    
    run_id = None
    
    if args.skip_simulation:
        if args.run_id:
            run_id = args.run_id
            print(f"Skipping simulation, using run_id: {run_id}")
        else:
            # Find latest run
            runs_dir = Path(args.out_root)
            if runs_dir.exists():
                run_dirs = sorted([d for d in runs_dir.iterdir() if d.is_dir()], 
                                key=lambda x: x.stat().st_mtime, reverse=True)
                if run_dirs:
                    run_id = run_dirs[0].name
                    print(f"Skipping simulation, using latest run_id: {run_id}")
                else:
                    print("ERROR: No runs found in output directory")
                    sys.exit(1)
            else:
                print(f"ERROR: Runs directory not found: {runs_dir}")
                sys.exit(1)
    else:
        run_id = run_simulation(args)
        if not run_id:
            print("ERROR: Simulation did not produce a valid run_id")
            sys.exit(1)
    
    # Run visualization
    success = run_visualization(args, run_id)
    
    if success:
        print("\n" + "=" * 80)
        print("✓ PIPELINE COMPLETED SUCCESSFULLY")
        print("=" * 80)
        print(f"\nRun ID: {run_id}")
        print(f"Simulation output: {Path(args.out_root) / run_id}")
        print(f"Visualization: {Path(args.viz_output_dir) / f'kg_store_{run_id}_galaxy.png'}")
    else:
        print("\n" + "=" * 80)
        print("✗ PIPELINE FAILED")
        print("=" * 80)
        sys.exit(1)


if __name__ == "__main__":
    main()
