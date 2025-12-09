"""
Run distributed hyperparameter tuning with Ray Tune.

Usage:
    python scripts/run_tuning.py --num_samples 50 --max_epochs 100
"""

import argparse
import os
import sys
import json
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


def main():
    parser = argparse.ArgumentParser(description='Run Hyperparameter Tuning')

    # Ray settings
    parser.add_argument('--num_cpus', type=int, default=24, help='Total CPUs')
    parser.add_argument('--num_gpus', type=int, default=1, help='Total GPUs')
    parser.add_argument('--cpus_per_trial', type=int, default=2, help='CPUs per trial')
    parser.add_argument('--gpus_per_trial', type=float, default=0.25, help='GPUs per trial')

    # Search settings
    parser.add_argument('--num_samples', type=int, default=50, help='Number of trials')
    parser.add_argument('--max_epochs', type=int, default=100, help='Max epochs per trial')
    parser.add_argument('--grace_period', type=int, default=10, help='ASHA grace period')

    # Output settings
    parser.add_argument('--results_dir', type=str, default='ray_results', help='Results directory')
    parser.add_argument('--output_file', type=str, default=None, help='Output JSON file')

    args = parser.parse_args()

    print("=" * 60)
    print(" Ray Tune Hyperparameter Optimization")
    print("=" * 60)

    print(f"\nConfiguration:")
    print(f"  CPUs: {args.num_cpus}")
    print(f"  GPUs: {args.num_gpus}")
    print(f"  Trials: {args.num_samples}")
    print(f"  Max epochs: {args.max_epochs}")

    from tuning.ray_tuner import DistributedHyperparameterTuner

    # Initialize tuner
    tuner = DistributedHyperparameterTuner(
        num_gpus=args.num_gpus,
        num_cpus=args.num_cpus,
        cpus_per_trial=args.cpus_per_trial,
        gpus_per_trial=args.gpus_per_trial,
        results_dir=args.results_dir
    )

    print("\nSearch space:")
    for key, value in tuner.define_search_space().items():
        print(f"  {key}: {value}")

    print("\nStarting hyperparameter search...")
    start_time = datetime.now()

    results = tuner.run_search(
        num_samples=args.num_samples,
        max_epochs=args.max_epochs,
        grace_period=args.grace_period
    )

    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    print(f"\nSearch completed in {duration:.2f} seconds")

    # Get best config
    best_config = tuner.get_best_config()
    print("\nBest configuration:")
    for key, value in best_config.items():
        if key != 'max_epochs':
            print(f"  {key}: {value}")

    # Get results summary
    df = tuner.get_analysis_df()
    print(f"\nTotal trials: {len(df)}")

    # Save results
    if args.output_file:
        output = {
            'best_config': {k: v for k, v in best_config.items() if k != 'max_epochs'},
            'duration_seconds': duration,
            'num_trials': len(df),
            'timestamp': end_time.isoformat()
        }

        with open(args.output_file, 'w') as f:
            json.dump(output, f, indent=2)
        print(f"\nResults saved to {args.output_file}")

    tuner.shutdown()


if __name__ == '__main__':
    main()
