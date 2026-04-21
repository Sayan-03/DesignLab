#!/usr/bin/env python3
"""
compare_experiments.py — Compare results across experiment runs.

Scans the experiments/ directory, reads metadata and results from each
run, and prints a comparison table.  Useful for building the multi-
experiment section of your project report.

Usage:
    python3 scripts/compare_experiments.py
    python3 scripts/compare_experiments.py --type data_leakage
    python3 scripts/compare_experiments.py --type pointer_chase
"""

import os
import sys
import glob
import argparse

def parse_metadata(path):
    """Parse a metadata.txt file into a dict."""
    meta = {}
    try:
        with open(path) as f:
            for line in f:
                if ':' in line:
                    key, val = line.split(':', 1)
                    meta[key.strip()] = val.strip()
    except FileNotFoundError:
        pass
    return meta

def parse_leakage_report(path):
    """Extract key metrics from leakage_report.txt."""
    info = {}
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith('Bit errors'):
                    parts = line.split(':')[1].strip().split('/')
                    info['bit_errors'] = parts[0].strip()
                    info['total_bits'] = parts[1].strip()
                elif line.startswith('BER'):
                    info['ber'] = line.split(':')[1].strip().split()[0]
                elif line.startswith('Elapsed'):
                    info['elapsed_ms'] = line.split(':')[1].strip().split()[0]
                elif line.startswith('Bandwidth'):
                    info['bandwidth_bps'] = line.split(':')[1].strip().split()[0]
                elif line.startswith('Probe iters'):
                    info['probe_iters'] = line.split(':')[1].strip()
                elif line.startswith('Threshold'):
                    info['threshold'] = line.split(':')[1].strip().split()[0]
    except FileNotFoundError:
        pass
    return info

def parse_prime_probe_summary(path):
    """Extract stats from prime_probe_summary.txt."""
    info = {}
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line.startswith('No-victim'):
                    info['nv_stats'] = line.split(':')[1].strip()
                elif line.startswith('With-victim'):
                    info['wv_stats'] = line.split(':')[1].strip()
                elif line.startswith('Delta'):
                    info['delta'] = line.split(':')[1].strip()
    except FileNotFoundError:
        pass
    return info

def main():
    parser = argparse.ArgumentParser(description='Compare experiment runs')
    parser.add_argument('--type', '-t', default=None,
                        help='Filter by experiment type (e.g. data_leakage, pointer_chase)')
    parser.add_argument('--dir', '-d', default='experiments',
                        help='Experiments directory (default: experiments/)')
    args = parser.parse_args()

    exp_dirs = sorted(glob.glob(os.path.join(args.dir, '*/')))
    if not exp_dirs:
        print(f"No experiments found in {args.dir}/")
        sys.exit(1)

    # Filter by type if requested
    if args.type:
        exp_dirs = [d for d in exp_dirs if args.type in os.path.basename(d.rstrip('/'))]

    print()
    print("=" * 80)
    print("  EXPERIMENT COMPARISON")
    print("=" * 80)

    # Group by experiment type
    groups = {}
    for d in exp_dirs:
        meta = parse_metadata(os.path.join(d, 'metadata.txt'))
        exp_type = meta.get('experiment', 'unknown')
        if exp_type not in groups:
            groups[exp_type] = []
        groups[exp_type].append((d, meta))

    for exp_type, runs in groups.items():
        print(f"\n{'─' * 80}")
        print(f"  Type: {exp_type}  ({len(runs)} run{'s' if len(runs) > 1 else ''})")
        print(f"{'─' * 80}")

        if exp_type == 'data_leakage':
            print(f"  {'Seed':<12} {'Bits':<8} {'Probe':<8} "
                  f"{'BER':<12} {'Bandwidth':<14} {'Elapsed':<12} {'Dir'}")
            for d, meta in runs:
                rpt = parse_leakage_report(os.path.join(d, 'leakage_report.txt'))
                print(f"  {meta.get('seed','?'):<12} "
                      f"{meta.get('msg_bits','?'):<8} "
                      f"{meta.get('probe_iters','?'):<8} "
                      f"{rpt.get('ber','?'):<12} "
                      f"{rpt.get('bandwidth_bps','?'):<14} "
                      f"{rpt.get('elapsed_ms','?'):<12} "
                      f"{os.path.basename(d.rstrip('/'))}")

        elif exp_type == 'prime_probe':
            print(f"  {'Seed':<12} {'Trials':<10} {'No-Victim':<25} "
                  f"{'With-Victim':<25} {'Dir'}")
            for d, meta in runs:
                pp = parse_prime_probe_summary(
                    os.path.join(d, 'prime_probe_summary.txt'))
                print(f"  {meta.get('seed','?'):<12} "
                      f"{meta.get('repeat','?'):<10} "
                      f"{pp.get('nv_stats','?'):<25} "
                      f"{pp.get('wv_stats','?'):<25} "
                      f"{os.path.basename(d.rstrip('/'))}")

        else:
            print(f"  {'Seed':<12} {'Repeat':<10} {'MaxPages':<12} {'Dir'}")
            for d, meta in runs:
                print(f"  {meta.get('seed','?'):<12} "
                      f"{meta.get('repeat','?'):<10} "
                      f"{meta.get('max_pages','?'):<12} "
                      f"{os.path.basename(d.rstrip('/'))}")

    print(f"\n{'=' * 80}")
    print(f"  Total: {len(exp_dirs)} experiment run(s)")
    print(f"{'=' * 80}\n")

if __name__ == '__main__':
    main()
