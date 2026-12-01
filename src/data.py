
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw"
FIGURES_DIR = ROOT_DIR / "figures"


# Land-cover class names
CLASS_NAMES = {
    0: "Unlabeled",
    1: "Asphalt",
    2: "Meadows",
    3: "Gravel",
    4: "Trees",
    5: "Painted metal sheets",
    6: "Bare soil",
    7: "Bitumen",
    8: "Self-blocking bricks",
    9: "Shadows"
}


# Colors for the ground truth map
CLASS_COLORS = [
    "#000000",
    "#808080",
    "#90EE90",
    "#D2B48C",
    "#228B22",
    "#00FFFF",
    "#A0522D",
    "#800080",
    "#FF6347",
    "#0000FF"
]


def load_dataset():
    """Load the Pavia University image and ground truth."""

    image = loadmat(DATA_DIR / "PaviaU.mat")["paviaU"]
    ground_truth = loadmat(
        DATA_DIR / "PaviaU_gt.mat"
    )["paviaU_gt"]

    return image, ground_truth


def verify_dataset(image, ground_truth):
    """Verify dataset dimensions and class labels."""

    if image.shape != (610, 340, 103):
        raise ValueError("Unexpected image dimensions.")

    if ground_truth.shape != (610, 340):
        raise ValueError("Unexpected ground truth dimensions.")

    if not np.array_equal(
        np.unique(ground_truth), np.arange(10)
    ):
        raise ValueError("Unexpected class labels.")

    print("Image shape:", image.shape)
    print("Ground truth shape:", ground_truth.shape)
    print("Number of spectral bands:", image.shape[2])
    print("Unique labels:", np.unique(ground_truth))

    labels, counts = np.unique(
        ground_truth, return_counts=True
    )

    print("\nClass Distribution:")

    for label, count in zip(labels, counts):
        print(f"{label} - {CLASS_NAMES[label]}: {count}")

    print("\nTotal pixels:", ground_truth.size)
    print("Labeled pixels:", np.count_nonzero(ground_truth))
    print("Unlabeled pixels:", np.sum(ground_truth == 0))


def get_labeled_pixels(image, ground_truth):
    """Extract labeled spectral features, labels and coordinates."""

    mask = ground_truth > 0

    X = image[mask]
    y = ground_truth[mask]
    coordinates = np.argwhere(mask)

    return X, y, coordinates


def save_figure(fig, filename):
    """Save a figure to the project figures directory."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )


def plot_class_distribution(ground_truth):
    """Plot the distribution of labeled pixels."""

    labels, counts = np.unique(
        ground_truth, return_counts=True
    )

    class_labels = labels[labels != 0]
    class_counts = counts[labels != 0]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        [CLASS_NAMES[label] for label in class_labels],
        class_counts,
        color="steelblue"
    )

    ax.set_xlabel("Number of Pixels")
    ax.set_ylabel("Land-Cover Class")
    ax.set_title("Pavia University - Class Distribution")
    ax.invert_yaxis()

    save_figure(fig, "class_distribution.png")

    return fig


def plot_ground_truth(ground_truth):
    """Visualize the spatial distribution of class labels."""

    cmap = ListedColormap(CLASS_COLORS)
    norm = BoundaryNorm(
        np.arange(-0.5, 10.5, 1), cmap.N
    )

    fig, ax = plt.subplots(figsize=(9, 10))

    ax.imshow(
        ground_truth,
        cmap=cmap,
        norm=norm,
        interpolation="nearest"
    )

    ax.set_title("Pavia University - Ground Truth Map")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    legend_elements = [
        Patch(
            facecolor=CLASS_COLORS[i],
            label=CLASS_NAMES[i]
        )
        for i in range(10)
    ]

    ax.legend(
        handles=legend_elements,
        loc="upper left",
        bbox_to_anchor=(1.02, 1)
    )

    save_figure(fig, "ground_truth_map.png")

    return fig


def compute_mean_spectra(image, ground_truth):
    """Calculate the mean spectral signature of each class."""

    mean_spectra = {}

    for class_id in range(1, 10):
        class_pixels = image[ground_truth == class_id]

        mean_spectra[class_id] = np.mean(
            class_pixels, axis=0
        )

    return mean_spectra


def plot_mean_spectra(mean_spectra):
    """Plot the mean spectral signatures."""

    bands = np.arange(1, len(mean_spectra[1]) + 1)

    fig, ax = plt.subplots(figsize=(12, 7))

    for class_id in range(1, 10):
        ax.plot(
            bands,
            mean_spectra[class_id],
            label=CLASS_NAMES[class_id],
            linewidth=1.8
        )

    ax.set_xlabel("Spectral Band")
    ax.set_ylabel("Mean Spectral Value")
    ax.set_title(
        "Pavia University - Class-Mean Spectral Signatures"
    )

    ax.legend()
    ax.grid(alpha=0.25)

    save_figure(fig, "class_mean_spectra.png")

    return fig


def spectral_angle(x, y):
    """Calculate the spectral angle in degrees."""

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    denominator = np.linalg.norm(x) * np.linalg.norm(y)

    if denominator == 0:
        raise ValueError(
            "Spectral angle is undefined for zero vectors."
        )

    cosine = np.dot(x, y) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


def compute_spectral_angles(mean_spectra):
    """Calculate the pairwise spectral angle matrix."""

    similarity_matrix = np.zeros((9, 9))

    for i in range(9):
        for j in range(i + 1, 9):

            angle = spectral_angle(
                mean_spectra[i + 1],
                mean_spectra[j + 1]
            )

            similarity_matrix[i, j] = angle
            similarity_matrix[j, i] = angle

    return similarity_matrix


def print_spectral_analysis(similarity_matrix):
    """Print similar, dissimilar and nearest class pairs."""

    pairs = []

    for i in range(9):
        for j in range(i + 1, 9):
            pairs.append((
                CLASS_NAMES[i + 1],
                CLASS_NAMES[j + 1],
                similarity_matrix[i, j]
            ))

    pairs.sort(key=lambda pair: pair[2])

    print("\nMost Spectrally Similar Class Pairs:")

    for class1, class2, angle in pairs[:5]:
        print(f"{class1} - {class2}: {angle:.2f} degrees")

    print("\nMost Spectrally Dissimilar Class Pairs:")

    for class1, class2, angle in pairs[-5:][::-1]:
        print(f"{class1} - {class2}: {angle:.2f} degrees")

    nearest_angles = similarity_matrix.copy()

    np.fill_diagonal(nearest_angles, np.inf)

    print("\nNearest Spectral Neighbor of Each Class:")

    for i in range(9):
        nearest = np.argmin(nearest_angles[i])
        angle = nearest_angles[i, nearest]

        print(
            f"{CLASS_NAMES[i + 1]} -> "
            f"{CLASS_NAMES[nearest + 1]}: "
            f"{angle:.2f} degrees"
        )


def plot_spectral_angles(similarity_matrix):
    """Visualize pairwise spectral angles as a heatmap."""

    fig, ax = plt.subplots(figsize=(11, 9))

    heatmap = ax.imshow(
        similarity_matrix,
        cmap="viridis"
    )

    class_names = [
        CLASS_NAMES[i] for i in range(1, 10)
    ]

    ax.set_xticks(range(9))
    ax.set_yticks(range(9))

    ax.set_xticklabels(
        class_names,
        rotation=45,
        ha="right"
    )

    ax.set_yticklabels(class_names)

    for i in range(9):
        for j in range(9):
            value = similarity_matrix[i, j]

            ax.text(
                j, i,
                f"{value:.1f}",
                ha="center",
                va="center",
                color=(
                    "white"
                    if value < similarity_matrix.max() / 2
                    else "black"
                )
            )

    fig.colorbar(
        heatmap,
        ax=ax,
        label="Spectral Angle (degrees)"
    )

    ax.set_title(
        "Pavia University - Pairwise Spectral Angles"
    )

    save_figure(fig, "spectral_similarity.png")

    return fig


def main():
    """Run the complete exploratory data analysis."""

    image, ground_truth = load_dataset()

    verify_dataset(image, ground_truth)

    X, y, coordinates = get_labeled_pixels(
        image, ground_truth
    )

    print("\nLabeled Data Shapes:")
    print("Features:", X.shape)
    print("Labels:", y.shape)
    print("Coordinates:", coordinates.shape)

    plot_class_distribution(ground_truth)
    plot_ground_truth(ground_truth)

    mean_spectra = compute_mean_spectra(
        image, ground_truth
    )

    plot_mean_spectra(mean_spectra)

    similarity_matrix = compute_spectral_angles(
        mean_spectra
    )

    print_spectral_analysis(similarity_matrix)
    plot_spectral_angles(similarity_matrix)

    print("\nData exploration completed successfully.")
    print("Figures saved to:", FIGURES_DIR)

    plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
