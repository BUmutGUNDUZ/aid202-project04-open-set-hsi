import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import binary_dilation
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

import json
from pathlib import Path

if __package__:
    from .data import (
        load_dataset,
        get_labeled_pixels,
        save_figure
    )
else:
    from data import (
        load_dataset,
        get_labeled_pixels,
        save_figure
    )

BLOCK_SIZE = 30
BUFFER_SIZE = 3

# Seed 81 was selected through a class-coverage search
# starting from seed 42, using an initial 5-pixel buffer
# and minimum train/validation/test counts of 50/50/100.
# The final buffer was reduced to 3 pixels to improve
# labeled data retention while meeting the final budgets.
SELECTED_SPLIT_SEED = 81
VALIDATION_SEED = 123

TRAIN_RATIO = 0.60
VAL_RATIO = 0.20
TEST_RATIO = 0.20

TRAINING_BUDGETS = [10, 30, 100]
EXPERIMENT_SEEDS = [0, 1, 2]

VALIDATION_SAMPLES_PER_CLASS = 100

MIN_TRAIN_PER_CLASS = max(TRAINING_BUDGETS)
MIN_VAL_PER_CLASS = VALIDATION_SAMPLES_PER_CLASS
MIN_TEST_PER_CLASS = 100


SCENARIOS = {
    "A": [7],
    "B": [5]
}

ALL_CLASSES = list(range(1, 10))

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT_DIR / "configs"

SPLIT_ID = "spatial_b30_buf3_seed81"

def create_spatial_blocks(image_shape, block_size=BLOCK_SIZE):
    """Assign a unique spatial block ID to each pixel."""

    height, width = image_shape[:2]

    n_block_rows = (height + block_size - 1) // block_size
    n_block_cols = (width + block_size - 1) // block_size

    row_blocks = np.arange(height) // block_size
    col_blocks = np.arange(width) // block_size

    block_map = (
        row_blocks[:, None] * n_block_cols
        + col_blocks[None, :]
    )

    return block_map, n_block_rows, n_block_cols

def assign_blocks_to_partitions(
    block_map, seed=SELECTED_SPLIT_SEED
):
    """Randomly assign complete spatial blocks to partitions."""

    block_ids = np.unique(block_map)

    rng = np.random.default_rng(seed)
    shuffled_blocks = rng.permutation(block_ids)

    n_blocks = len(shuffled_blocks)

    n_train = int(n_blocks * TRAIN_RATIO)
    n_val = int(n_blocks * VAL_RATIO)

    train_blocks = shuffled_blocks[:n_train]

    val_blocks = shuffled_blocks[
        n_train:n_train + n_val
    ]

    test_blocks = shuffled_blocks[n_train + n_val:]

    return train_blocks, val_blocks, test_blocks

def create_partition_map(
    block_map, train_blocks, val_blocks, test_blocks
):
    """Create a pixel-level map of spatial partitions."""

    partition_map = np.full(
        block_map.shape, -1, dtype=np.int8
    )

    partition_map[np.isin(block_map, train_blocks)] = 0
    partition_map[np.isin(block_map, val_blocks)] = 1
    partition_map[np.isin(block_map, test_blocks)] = 2

    return partition_map

def apply_spatial_buffer(
    partition_map, buffer_size=BUFFER_SIZE
):
    """Exclude pixels close to a different spatial partition."""

    buffered_map = partition_map.copy()

    if buffer_size == 0:
        return buffered_map

    structure = np.ones((3, 3), dtype=bool)

    for partition_id in [0, 1, 2]:

        current_mask = partition_map == partition_id

        other_mask = (
            (partition_map >= 0)
            & (partition_map != partition_id)
        )

        expanded_other = binary_dilation(
            other_mask,
            structure=structure,
            iterations=buffer_size
        )

        buffer_mask = current_mask & expanded_other

        buffered_map[buffer_mask] = -1

    return buffered_map

def print_class_coverage(ground_truth, partition_map):
    """Report labeled pixel counts per class and partition."""

    print("\nClass coverage summary")
    print("-" * 65)

    print(
        f"{'Class':<8}"
        f"{'Total':>10}"
        f"{'Train':>10}"
        f"{'Val':>10}"
        f"{'Test':>10}"
        f"{'Excluded':>12}"
    )

    print("-" * 65)

    for class_id in range(1, 10):

        class_mask = ground_truth == class_id

        total = np.sum(class_mask)
        train = np.sum(class_mask & (partition_map == 0))
        val = np.sum(class_mask & (partition_map == 1))
        test = np.sum(class_mask & (partition_map == 2))
        excluded = np.sum(class_mask & (partition_map == -1))

        assert total == train + val + test + excluded

        print(
            f"{class_id:<8}"
            f"{total:>10}"
            f"{train:>10}"
            f"{val:>10}"
            f"{test:>10}"
            f"{excluded:>12}"
        )

    print("-" * 65)


def check_class_coverage(ground_truth, partition_map):
    """Check whether all classes meet minimum sample requirements."""

    for class_id in range(1, 10):

        class_mask = ground_truth == class_id

        train_count = np.sum(
            class_mask & (partition_map == 0)
        )

        val_count = np.sum(
            class_mask & (partition_map == 1)
        )

        test_count = np.sum(
            class_mask & (partition_map == 2)
        )

        if train_count < MIN_TRAIN_PER_CLASS:
            return False

        if val_count < MIN_VAL_PER_CLASS:
            return False

        if test_count < MIN_TEST_PER_CLASS:
            return False

    return True



def analyze_buffer_sizes(ground_truth, partition_map):
    """Compare data retention and class coverage across buffer sizes."""

    labeled_mask = ground_truth > 0
    total_labeled = np.sum(labeled_mask)

    print("\nBuffer size analysis")
    print("-" * 90)

    print(
        f"{'Buffer':>8}"
        f"{'Pixel loss %':>15}"
        f"{'Label loss %':>15}"
        f"{'Min train':>12}"
        f"{'Min val':>12}"
        f"{'Min test':>12}"
        f"{'Valid':>10}"
    )

    print("-" * 90)

    for buffer_size in range(6):

        buffered_map = apply_spatial_buffer(
            partition_map, buffer_size
        )

        excluded_mask = buffered_map == -1

        pixel_loss = (
            np.sum(excluded_mask) / partition_map.size * 100
        )

        label_loss = (
            np.sum(excluded_mask & labeled_mask)
            / total_labeled * 100
        )

        train_counts = []
        val_counts = []
        test_counts = []

        for class_id in range(1, 10):

            class_mask = ground_truth == class_id

            train_counts.append(
                np.sum(class_mask & (buffered_map == 0))
            )

            val_counts.append(
                np.sum(class_mask & (buffered_map == 1))
            )

            test_counts.append(
                np.sum(class_mask & (buffered_map == 2))
            )

        min_train = min(train_counts)
        min_val = min(val_counts)
        min_test = min(test_counts)

        is_valid = (
            min_train >= MIN_TRAIN_PER_CLASS
            and min_val >= MIN_VAL_PER_CLASS
            and min_test >= MIN_TEST_PER_CLASS
        )

        print(
            f"{buffer_size:>8}"
            f"{pixel_loss:>14.2f}%"
            f"{label_loss:>14.2f}%"
            f"{min_train:>12}"
            f"{min_val:>12}"
            f"{min_test:>12}"
            f"{'Yes' if is_valid else 'No':>10}"
        )

    print("-" * 90)

def plot_spatial_split(partition_map, buffered_map, buffer_size):
    """Visualize spatial partitions before and after buffering."""

    colors = [
        "#BDBDBD",  # Excluded
        "#377EB8",  # Train
        "#FFB000",  # Validation
        "#4DAF4A"   # Test
    ]

    cmap = ListedColormap(colors)

    norm = BoundaryNorm(
        [-1.5, -0.5, 0.5, 1.5, 2.5],
        cmap.N
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 9))

    axes[0].imshow(
        partition_map,
        cmap=cmap,
        norm=norm,
        interpolation="nearest"
    )

    axes[0].set_title("Before Spatial Buffer")

    axes[1].imshow(
        buffered_map,
        cmap=cmap,
        norm=norm,
        interpolation="nearest"
    )

    axes[1].set_title(
        f"After Spatial Buffer ({buffer_size} pixels)"
    )

    for ax in axes:
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")

    legend_elements = [
        Patch(facecolor=colors[1], label="Train"),
        Patch(facecolor=colors[2], label="Validation"),
        Patch(facecolor=colors[3], label="Test"),
        Patch(facecolor=colors[0], label="Excluded")
    ]

    fig.legend(
        handles=legend_elements,
        loc="lower center",
        ncol=4
    )

    save_figure(
        fig,
        f"spatial_split_buffer_{buffer_size}.png"
    )

    plt.show()
    plt.close(fig)

def verify_spatial_split(
    block_map,
    train_blocks,
    val_blocks,
    test_blocks,
    partition_map,
    buffered_map,
    buffer_size
):
    """Verify block assignment and spatial separation."""

    # Check that partitions do not share blocks
    assert len(np.intersect1d(train_blocks, val_blocks)) == 0
    assert len(np.intersect1d(train_blocks, test_blocks)) == 0
    assert len(np.intersect1d(val_blocks, test_blocks)) == 0

    print("Block overlap check passed.")

    # Check that every block is assigned
    all_blocks = np.concatenate([
        train_blocks, val_blocks, test_blocks
    ])

    assert np.array_equal(
        np.sort(all_blocks),
        np.unique(block_map)
    )

    assert np.all(partition_map >= 0)

    print("Block assignment check passed.")

    # Check that retained pixels keep their original partition
    retained_mask = buffered_map >= 0

    assert np.array_equal(
        buffered_map[retained_mask],
        partition_map[retained_mask]
    )

    print("Partition consistency check passed.")

    # Check spatial separation between partitions
    if buffer_size > 0:

        for partition_id in [0, 1, 2]:

            current_mask = buffered_map == partition_id

            other_mask = (
                (buffered_map >= 0)
                & (buffered_map != partition_id)
            )

            expanded_other = binary_dilation(
                other_mask,
                structure=np.ones((3, 3), dtype=bool),
                iterations=2 * buffer_size
            )

            assert not np.any(
                current_mask & expanded_other
            )

    print("Spatial separation check passed.")

    print("All spatial verification checks passed.")


def sample_nested_training_indices(
    y,
    pixel_partitions,
    known_classes,
    budgets,
    seed
):
    """Select nested training samples for each known class."""

    rng = np.random.default_rng(seed)

    budgets = sorted(set(budgets))
    max_budget = max(budgets)

    sampled_indices = {
        budget: [] for budget in budgets
    }

    for class_id in sorted(known_classes):

        # Find eligible training samples
        candidates = np.flatnonzero(
            (y == class_id)
            & (pixel_partitions == 0)
        )

        if len(candidates) < max_budget:
            raise ValueError(
                f"Class {class_id} has insufficient "
                f"training samples."
            )

        # Shuffle once per class
        shuffled = rng.permutation(candidates)

        # Use nested subsets of the same shuffled indices
        for budget in budgets:

            sampled_indices[budget].append(
                shuffled[:budget]
            )

    return {
        budget: np.concatenate(indices)
        for budget, indices in sampled_indices.items()
    }


def sample_validation_indices(
    y,
    pixel_partitions,
    known_classes,
    samples_per_class,
    seed
):
    """Select a fixed validation subset from known classes."""

    rng = np.random.default_rng(seed)

    validation_indices = []

    for class_id in sorted(known_classes):

        candidates = np.flatnonzero(
            (y == class_id)
            & (pixel_partitions == 1)
        )

        if len(candidates) < samples_per_class:
            raise ValueError(
                f"Class {class_id} has insufficient "
                f"validation samples."
            )

        selected = rng.choice(
            candidates,
            size=samples_per_class,
            replace=False
        )

        validation_indices.append(selected)

    return np.concatenate(validation_indices)



def select_test_indices(y, pixel_partitions):
    """Select all labeled pixels in the test partition."""

    test_indices = np.flatnonzero(
        (y > 0) & (pixel_partitions == 2)
    )

    return test_indices


def generate_experiment_splits(y, pixel_partitions):
    """Generate shared sample indices for all experiments."""

    experiment_splits = {}

    test_indices = select_test_indices(
        y, pixel_partitions
    )

    for scenario, unknown_classes in SCENARIOS.items():

        known_classes = [
            class_id
            for class_id in ALL_CLASSES
            if class_id not in unknown_classes
        ]

        # Fixed validation set for each scenario
        validation_indices = sample_validation_indices(
            y,
            pixel_partitions,
            known_classes,
            VALIDATION_SAMPLES_PER_CLASS,
            VALIDATION_SEED
        )

        scenario_splits = {
            "known_classes": known_classes,
            "unknown_classes": unknown_classes,
            "validation_indices": validation_indices,
            "test_indices": test_indices,
            "training_indices": {}
        }

        for seed in EXPERIMENT_SEEDS:

            training_indices = sample_nested_training_indices(
                y,
                pixel_partitions,
                known_classes,
                TRAINING_BUDGETS,
                seed
            )

            scenario_splits["training_indices"][seed] = (
                training_indices
            )

        experiment_splits[scenario] = scenario_splits

    return experiment_splits

def verify_experiment_splits(
    experiment_splits,
    y,
    pixel_partitions
):
    """Verify all experimental conditions."""

    checked_conditions = 0

    assert set(experiment_splits) == set(SCENARIOS)

    expected_test = select_test_indices(
        y, pixel_partitions
    )

    for scenario, splits in experiment_splits.items():

        known_classes = splits["known_classes"]
        unknown_classes = splits["unknown_classes"]

        val_indices = splits["validation_indices"]
        test_indices = splits["test_indices"]

        # Verify scenario class definitions
        assert unknown_classes == SCENARIOS[scenario]

        assert set(known_classes).isdisjoint(
            unknown_classes
        )

        assert set(known_classes + unknown_classes) == set(
            ALL_CLASSES
        )

        # Verify validation samples
        assert np.all(pixel_partitions[val_indices] == 1)
        assert np.all(np.isin(y[val_indices], known_classes))

        assert np.array_equal(
            np.unique(y[test_indices]),
            ALL_CLASSES
        )

        assert len(np.unique(test_indices)) == len(
            test_indices
        )

        assert set(splits["training_indices"]) == set(
            EXPERIMENT_SEEDS
        )

        assert len(np.unique(val_indices)) == len(val_indices)

        for class_id in known_classes:
            assert np.sum(y[val_indices] == class_id) == (
                VALIDATION_SAMPLES_PER_CLASS
            )

        # Verify validation reproducibility
        repeated_val = sample_validation_indices(
            y,
            pixel_partitions,
            known_classes,
            VALIDATION_SAMPLES_PER_CLASS,
            VALIDATION_SEED
        )

        assert np.array_equal(val_indices, repeated_val)

        # Verify shared test set
        assert np.array_equal(test_indices, expected_test)
        assert np.all(pixel_partitions[test_indices] == 2)

        assert len(np.intersect1d(
            val_indices, test_indices
        )) == 0

        for seed, budgets in splits["training_indices"].items():

            assert set(budgets) == set(TRAINING_BUDGETS)

            previous_indices = None

            # Verify training reproducibility
            repeated_training = sample_nested_training_indices(
                y,
                pixel_partitions,
                known_classes,
                TRAINING_BUDGETS,
                seed
            )

            for budget in sorted(TRAINING_BUDGETS):

                train_indices = budgets[budget]

                # Verify partition membership
                assert np.all(
                    pixel_partitions[train_indices] == 0
                )

                # Verify known class membership
                assert np.all(
                    np.isin(y[train_indices], known_classes)
                )

                # Verify sample uniqueness
                assert len(np.unique(train_indices)) == len(
                    train_indices
                )

                # Verify class balance
                for class_id in known_classes:

                    assert np.sum(
                        y[train_indices] == class_id
                    ) == budget

                # Verify partition disjointness
                assert len(np.intersect1d(
                    train_indices, val_indices
                )) == 0

                assert len(np.intersect1d(
                    train_indices, test_indices
                )) == 0

                # Verify nested sampling
                if previous_indices is not None:

                    assert np.all(
                        np.isin(previous_indices, train_indices)
                    )

                previous_indices = train_indices

                # Verify reproducibility
                assert np.array_equal(
                    train_indices,
                    repeated_training[budget]
                )

                checked_conditions += 1

                print(
                    f"Scenario {scenario} | "
                    f"Seed {seed} | "
                    f"Budget {budget}: PASSED"
                )

    expected_conditions = (
        len(SCENARIOS)
        * len(EXPERIMENT_SEEDS)
        * len(TRAINING_BUDGETS)
    )

    assert checked_conditions == expected_conditions

    print(
        f"\nAll {checked_conditions} experimental "
        "conditions passed verification."
    )

def print_experiment_summary(experiment_splits, y):
    """Report sample counts for all experimental conditions."""

    print("\nAll experimental conditions")
    print("-" * 65)

    print(
        f"{'Scenario':<12}"
        f"{'Seed':>6}"
        f"{'Budget':>9}"
        f"{'Train':>10}"
        f"{'Val':>10}"
        f"{'Test':>10}"
    )

    total_conditions = 0

    for scenario, splits in experiment_splits.items():

        for seed, budgets in splits["training_indices"].items():

            for budget, indices in budgets.items():

                print(
                    f"{scenario:<12}"
                    f"{seed:>6}"
                    f"{budget:>9}"
                    f"{len(indices):>10}"
                    f"{len(splits['validation_indices']):>10}"
                    f"{len(splits['test_indices']):>10}"
                )

                total_conditions += 1

    print("-" * 65)
    print("Total experimental conditions:", total_conditions)

    print("\nScenario test distributions")

    for scenario, splits in experiment_splits.items():

        test_indices = splits["test_indices"]

        unknown_mask = np.isin(
            y[test_indices],
            splits["unknown_classes"]
        )

        n_unknown = np.sum(unknown_mask)
        n_known = len(test_indices) - n_unknown

        prevalence = n_unknown / len(test_indices) * 100

        print(f"\nScenario {scenario}")
        print("Unknown classes:", splits["unknown_classes"])
        print("Known test samples:", n_known)
        print("Unknown test samples:", n_unknown)
        print("Unknown prevalence:", f"{prevalence:.2f}%")


def save_experiment_splits(
    experiment_splits,
    train_blocks,
    val_blocks,
    test_blocks,
    image_shape,
    n_labeled_pixels
):
    """Save shared experimental splits to a JSON file."""

    config = {
        "schema_version": 1,
        "dataset": "Pavia University",
        "split_id": SPLIT_ID,
        "image_shape": list(image_shape),
        "n_labeled_pixels": n_labeled_pixels,

        "index_format": (
            "Zero-based indices into the labeled pixel arrays "
            "returned by get_labeled_pixels(), in row-major order."
        ),

        "spatial_split": {
            "block_size": BLOCK_SIZE,
            "buffer_size": BUFFER_SIZE,
            "spatial_seed": SELECTED_SPLIT_SEED,

            "train_ratio": TRAIN_RATIO,
            "validation_ratio": VAL_RATIO,
            "test_ratio": TEST_RATIO,

            "train_blocks": train_blocks.tolist(),
            "validation_blocks": val_blocks.tolist(),
            "test_blocks": test_blocks.tolist()
        },

        "sampling": {
            "training_budgets": TRAINING_BUDGETS,
            "experiment_seeds": EXPERIMENT_SEEDS,
            "validation_seed": VALIDATION_SEED,
            "validation_samples_per_class":
                VALIDATION_SAMPLES_PER_CLASS,
            "nested_training": True
        },

        "scenarios": {}
    }

    for scenario, splits in experiment_splits.items():

        config["scenarios"][scenario] = {
            "known_classes": splits["known_classes"],
            "unknown_classes": splits["unknown_classes"],

            "validation_indices":
                splits["validation_indices"].tolist(),

            "test_indices":
                splits["test_indices"].tolist(),

            "training_indices": {
                str(seed): {
                    str(budget): indices.tolist()
                    for budget, indices in budgets.items()
                }
                for seed, budgets
                in splits["training_indices"].items()
            }
        }

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)

    output_path = CONFIG_DIR / "splits.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    print("\nExperiment splits saved to:")
    print(output_path)

    return output_path


def load_experiment_splits(file_path=None):
    """Load shared experimental splits from a JSON file."""

    if file_path is None:
        file_path = CONFIG_DIR / "splits.json"

    with open(file_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    if config["schema_version"] != 1:
        raise ValueError("Unsupported split schema version.")

    experiment_splits = {}

    for scenario, splits in config["scenarios"].items():

        experiment_splits[scenario] = {
            "known_classes": splits["known_classes"],
            "unknown_classes": splits["unknown_classes"],

            "validation_indices": np.array(
                splits["validation_indices"],
                dtype=np.int64
            ),

            "test_indices": np.array(
                splits["test_indices"],
                dtype=np.int64
            ),

            "training_indices": {
                int(seed): {
                    int(budget): np.array(
                        indices,
                        dtype=np.int64
                    )
                    for budget, indices in budgets.items()
                }
                for seed, budgets
                in splits["training_indices"].items()
            }
        }

    return config, experiment_splits

def verify_saved_splits(original_splits, loaded_splits):
    """Verify that saved and loaded sample indices are identical."""

    assert set(original_splits) == set(loaded_splits)

    for scenario, original in original_splits.items():

        loaded = loaded_splits[scenario]

        assert original["known_classes"] == loaded["known_classes"]
        assert original["unknown_classes"] == loaded["unknown_classes"]

        assert np.array_equal(
            original["validation_indices"],
            loaded["validation_indices"]
        )

        assert np.array_equal(
            original["test_indices"],
            loaded["test_indices"]
        )

        assert set(original["training_indices"]) == set(
            loaded["training_indices"]
        )

        for seed, budgets in original["training_indices"].items():

            assert set(budgets) == set(
                loaded["training_indices"][seed]
            )

            for budget, indices in budgets.items():

                assert np.array_equal(
                    indices,
                    loaded["training_indices"][seed][budget]
                )

        print(f"Scenario {scenario}: JSON verification passed.")

    print("\nAll saved sample indices match the original indices.")

def main():
    """Generate and verify the shared experimental splits."""

    image, ground_truth = load_dataset()

    # Create spatial blocks
    block_map, n_rows, n_cols = create_spatial_blocks(
        image.shape
    )

    print("Image shape:", image.shape)
    print("Total blocks:", n_rows * n_cols)

    # Assign blocks using the fixed spatial seed
    train_blocks, val_blocks, test_blocks = (
        assign_blocks_to_partitions(
            block_map,
            SELECTED_SPLIT_SEED
        )
    )

    partition_map = create_partition_map(
        block_map,
        train_blocks,
        val_blocks,
        test_blocks
    )

    # Apply the final spatial buffer
    buffered_map = apply_spatial_buffer(
        partition_map,
        BUFFER_SIZE
    )

    print("Selected split seed:", SELECTED_SPLIT_SEED)
    print("Buffer size:", BUFFER_SIZE)

    print("\nSpatial partition summary")
    print("Train blocks:", len(train_blocks))
    print("Validation blocks:", len(val_blocks))
    print("Test blocks:", len(test_blocks))

    # Report class coverage
    print("\nBefore applying buffer:")
    print_class_coverage(ground_truth, partition_map)

    print("\nAfter applying buffer:")
    print_class_coverage(ground_truth, buffered_map)

    assert check_class_coverage(
        ground_truth,
        buffered_map
    )

    print("\nClass coverage checks passed.")

    # Analyze the effect of different buffer sizes
    analyze_buffer_sizes(
        ground_truth,
        partition_map
    )

    # Verify spatial separation
    print("\nSpatial verification:")

    verify_spatial_split(
        block_map,
        train_blocks,
        val_blocks,
        test_blocks,
        partition_map,
        buffered_map,
        BUFFER_SIZE
    )

    # Obtain labeled pixels and their spatial partitions
    _, y, coordinates = get_labeled_pixels(
        image,
        ground_truth
    )

    pixel_partitions = buffered_map[
        coordinates[:, 0],
        coordinates[:, 1]
    ]

    # Generate all experimental conditions
    experiment_splits = generate_experiment_splits(
        y,
        pixel_partitions
    )

    # Verify all experimental conditions
    print("\nExperimental split verification:")

    verify_experiment_splits(
        experiment_splits,
        y,
        pixel_partitions
    )

    # Report experimental sample counts
    print_experiment_summary(
        experiment_splits,
        y
    )

    # Save the verified experimental splits
    output_path = save_experiment_splits(
        experiment_splits,
        train_blocks,
        val_blocks,
        test_blocks,
        image.shape,
        len(y)
    )

    # Reload the saved splits
    config, loaded_splits = load_experiment_splits(
        output_path
    )

    # Verify dataset and spatial metadata
    assert config["split_id"] == SPLIT_ID
    assert config["image_shape"] == list(image.shape)
    assert config["n_labeled_pixels"] == len(y)

    spatial_config = config["spatial_split"]

    assert spatial_config["block_size"] == BLOCK_SIZE
    assert spatial_config["buffer_size"] == BUFFER_SIZE
    assert spatial_config["spatial_seed"] == SELECTED_SPLIT_SEED

    assert np.array_equal(
        spatial_config["train_blocks"], train_blocks
    )

    assert np.array_equal(
        spatial_config["validation_blocks"], val_blocks
    )

    assert np.array_equal(
        spatial_config["test_blocks"], test_blocks
    )

    # Verify saved sample indices
    print("\nJSON round-trip verification:")

    verify_saved_splits(
        experiment_splits,
        loaded_splits
    )

    print("\nSplit configuration successfully verified.")

    # Visualize the final spatial split
    plot_spatial_split(
        partition_map,
        buffered_map,
        BUFFER_SIZE
    )


if __name__ == "__main__":
    main()