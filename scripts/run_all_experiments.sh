
#!/usr/bin/env bash

# Run the complete predefined open-set experiment grid.

set -euo pipefail

cd "$(dirname "$0")/.."

scenarios=(A B)
budgets=(10 30 100)
seeds=(0 1 2)

total=18
completed=0

for scenario in "${scenarios[@]}"; do
    for budget in "${budgets[@]}"; do
        for seed in "${seeds[@]}"; do

            echo ""
            echo "=================================================="
            echo "Experiment $((completed + 1)) / $total"
            echo "Scenario: $scenario | Budget: $budget | Seed: $seed"
            echo "=================================================="

            python -m src.experiments \
                --method all \
                --scenario "$scenario" \
                --budget "$budget" \
                --seed "$seed"

            completed=$((completed + 1))

            echo "Completed: $completed / $total"

        done
    done
done

echo ""
echo "All 18 experimental conditions completed."
echo "Expected number of method results: 90."
