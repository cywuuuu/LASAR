"""
Merge per-GPU n_steps files and generate per-sample n_steps mapping.

Usage: python scripts/merge_nsteps.py <temp_dir> <output_dir> <category>
"""
import json
import os
import glob
from collections import Counter
import sys


def main():
    temp_dir = sys.argv[1]
    output_dir = sys.argv[2]
    category = sys.argv[3]

    # Collect all per-GPU n_steps in order
    all_n_steps = []
    nsteps_files = glob.glob(os.path.join(temp_dir, "*_nsteps.json"))
    if not nsteps_files:
        print("[N_STEPS] No n_steps files found, skipping.")
        return

    gpu_ids = sorted([int(os.path.basename(f).replace("_nsteps.json", "")) for f in nsteps_files])
    for gid in gpu_ids:
        path = os.path.join(temp_dir, f"{gid}_nsteps.json")
        all_n_steps.extend(json.load(open(path)))

    total = len(all_n_steps)
    counts = Counter(all_n_steps)
    print(f"[N_STEPS] Total samples: {total}")
    for n_val in sorted(counts.keys()):
        print(f"[N_STEPS] n={n_val}: {counts[n_val]} ({counts[n_val]/total*100:.1f}%)")
    print(f"[N_STEPS] Mean: {sum(all_n_steps)/total:.2f}")

    # Save per-sample mapping with input/output from merged result
    result_file = os.path.join(output_dir, f"final_result_{category}.json")
    if os.path.exists(result_file):
        results = json.load(open(result_file))
        n_steps_data = []
        for i, r in enumerate(results):
            n_steps_data.append({
                "index": i,
                "input": r.get("input", ""),
                "output": r.get("output", ""),
                "n_steps": all_n_steps[i] if i < len(all_n_steps) else -1,
            })
        out_path = os.path.join(output_dir, f"n_steps_{category}.json")
        with open(out_path, "w") as f:
            json.dump(n_steps_data, f, indent=2)
        print(f"[N_STEPS] Per-sample mapping saved to: {out_path}")
    else:
        print(f"[N_STEPS] Warning: merged result file not found at {result_file}")


if __name__ == "__main__":
    main()
