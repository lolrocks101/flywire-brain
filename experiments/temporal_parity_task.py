"""
Controlled temporal-order benchmark task for the FlyWire topology experiment.

Scientific design
-----------------

The task tests whether recurrent network topology can retain and transform
temporal information.

There are 32 input neurons divided into four fixed groups of 8 neurons:

    G0 = neurons 0-7
    G1 = neurons 8-15
    G2 = neurons 16-23
    G3 = neurons 24-31

Each sample contains exactly four sequential events.

Every group fires exactly once per sample.

Therefore every sample has:

    - exactly 32 task spikes
    - exactly one spike from every input neuron
    - identical per-neuron spike counts across all samples
    - identical total spike count across all samples

The ONLY task information is the temporal ordering of the four groups.

Two sequence families are used:

    Class 0:
        G0 -> G1 -> G2 -> G3
        G3 -> G2 -> G1 -> G0

    Class 1:
        G0 -> G2 -> G1 -> G3
        G3 -> G1 -> G2 -> G0

Thus both classes contain exactly the same four groups and exactly the
same number of spikes.

A final-state readout is intended to be used downstream. The benchmark
should therefore evaluate whether recurrent dynamics preserve enough
information about the earlier sequence to classify the final state.

Eight distractor spikes are added outside the four event windows.

Distractor neurons are selected so that the total task structure remains
balanced.

Dataset:

    1200 samples
    800 train
    200 validation
    200 test

All splits are exactly 50/50.

The generator is deterministic for a fixed seed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ============================================================================
# Dataset container
# ============================================================================


@dataclass
class TemporalOrderDataset:
    spikes: np.ndarray
    labels: np.ndarray


# ============================================================================
# Task configuration
# ============================================================================


NUM_INPUT_NEURONS = 32

GROUP_SIZE = 8

NUM_GROUPS = 4

NUM_EVENTS = 4

DURATION_MS = 100

SPIKES_PER_EVENT = GROUP_SIZE

NUM_TASK_SPIKES = (
    NUM_EVENTS
    * SPIKES_PER_EVENT
)

NUM_DISTRACTOR_SPIKES = 8

TOTAL_SPIKES_PER_SAMPLE = (
    NUM_TASK_SPIKES
    + NUM_DISTRACTOR_SPIKES
)


# Four non-overlapping temporal windows.

EVENT_WINDOWS = [
    (10, 20),
    (30, 40),
    (50, 60),
    (70, 80),
]


# The readout should use a final-state window after the final event.

FINAL_STATE_WINDOW = (
    90,
    99,
)


# ============================================================================
# Input groups
# ============================================================================


INPUT_GROUPS = [
    np.arange(
        0,
        8,
        dtype=np.int32,
    ),
    np.arange(
        8,
        16,
        dtype=np.int32,
    ),
    np.arange(
        16,
        24,
        dtype=np.int32,
    ),
    np.arange(
        24,
        32,
        dtype=np.int32,
    ),
]


# ============================================================================
# Balanced temporal sequence families
# ============================================================================


CLASS_0_SEQUENCES = [
    (
        0,
        1,
        2,
        3,
    ),
    (
        3,
        2,
        1,
        0,
    ),
]


CLASS_1_SEQUENCES = [
    (
        0,
        2,
        1,
        3,
    ),
    (
        3,
        1,
        2,
        0,
    ),
]


# ============================================================================
# Distractor time locations
# ============================================================================


DISTRACTOR_ALLOWED_TIMES = np.array(
    [
        t
        for t in range(DURATION_MS)
        if not any(
            start <= t <= end
            for start, end in EVENT_WINDOWS
        )
    ],
    dtype=np.int32,
)


# ============================================================================
# Balanced label generation
# ============================================================================


def generate_balanced_labels(
    num_samples: int,
    rng: np.random.Generator,
) -> np.ndarray:

    if num_samples % 2 != 0:
        raise ValueError(
            "num_samples must be even."
        )

    half = num_samples // 2

    labels = np.concatenate(
        [
            np.zeros(
                half,
                dtype=np.int64,
            ),
            np.ones(
                half,
                dtype=np.int64,
            ),
        ]
    )

    rng.shuffle(labels)

    return labels


# ============================================================================
# Sequence selection
# ============================================================================


def choose_sequence(
    label: int,
    rng: np.random.Generator,
) -> tuple[int, int, int, int]:

    if label == 0:

        index = int(
            rng.integers(
                0,
                len(CLASS_0_SEQUENCES),
            )
        )

        return CLASS_0_SEQUENCES[index]

    if label == 1:

        index = int(
            rng.integers(
                0,
                len(CLASS_1_SEQUENCES),
            )
        )

        return CLASS_1_SEQUENCES[index]

    raise ValueError(
        "label must be 0 or 1."
    )


# ============================================================================
# Dataset generation
# ============================================================================


def generate_temporal_order_dataset(
    num_samples: int,
    duration_ms: int = DURATION_MS,
    num_input_neurons: int = NUM_INPUT_NEURONS,
    seed: int = 20260915,
) -> TemporalOrderDataset:

    if num_samples <= 0:
        raise ValueError(
            "num_samples must be positive."
        )

    if num_samples % 2 != 0:
        raise ValueError(
            "num_samples must be even."
        )

    if duration_ms < DURATION_MS:
        raise ValueError(
            f"duration_ms must be >= {DURATION_MS}."
        )

    if num_input_neurons != NUM_INPUT_NEURONS:
        raise ValueError(
            "This task requires exactly 32 input neurons."
        )

    rng = np.random.default_rng(seed)

    spikes = np.zeros(
        (
            num_samples,
            duration_ms,
            num_input_neurons,
        ),
        dtype=np.float32,
    )

    labels = generate_balanced_labels(
        num_samples,
        rng,
    )

    for sample_index in range(num_samples):

        label = int(
            labels[sample_index]
        )

        sequence = choose_sequence(
            label,
            rng,
        )

        # ---------------------------------------------------------------
        # Four temporal events.
        #
        # Every group fires exactly once.
        # Every neuron in the selected group fires exactly once.
        #
        # Therefore every neuron has identical total spike count across
        # every possible sample: exactly one task spike.
        # ---------------------------------------------------------------

        for event_index, (
            start,
            end,
        ) in enumerate(EVENT_WINDOWS):

            group_index = sequence[
                event_index
            ]

            group_neurons = INPUT_GROUPS[
                group_index
            ]

            selected_times = rng.choice(
                np.arange(
                    start,
                    end + 1,
                    dtype=np.int32,
                ),
                size=GROUP_SIZE,
                replace=False,
            )

            for neuron, time in zip(
                group_neurons,
                selected_times,
            ):

                spikes[
                    sample_index,
                    int(time),
                    int(neuron),
                ] = 1.0

        # ---------------------------------------------------------------
        # Distractors.
        #
        # Distractors occur outside all event windows.
        #
        # Use unique time/neuron pairs so exactly eight distractor spikes
        # are guaranteed.
        # ---------------------------------------------------------------

        distractor_times = rng.choice(
            DISTRACTOR_ALLOWED_TIMES,
            size=NUM_DISTRACTOR_SPIKES,
            replace=False,
        )

        distractor_neurons = rng.choice(
            np.arange(
                NUM_INPUT_NEURONS,
                dtype=np.int32,
            ),
            size=NUM_DISTRACTOR_SPIKES,
            replace=False,
        )

        for time, neuron in zip(
            distractor_times,
            distractor_neurons,
        ):

            spikes[
                sample_index,
                int(time),
                int(neuron),
            ] = 1.0

    return TemporalOrderDataset(
        spikes=spikes,
        labels=labels,
    )


# ============================================================================
# Balanced train / validation / test splitting
# ============================================================================


def split_dataset(
    dataset: TemporalOrderDataset,
    train_samples: int,
    validation_samples: int,
    test_samples: int,
    seed: int = 20260916,
):

    total_required = (
        train_samples
        + validation_samples
        + test_samples
    )

    if len(dataset.labels) != total_required:
        raise ValueError(
            "Dataset size does not match requested split."
        )

    for name, value in [
        ("train_samples", train_samples),
        (
            "validation_samples",
            validation_samples,
        ),
        ("test_samples", test_samples),
    ]:

        if value % 2 != 0:
            raise ValueError(
                f"{name} must be even."
            )

    rng = np.random.default_rng(seed)

    class0_indices = np.flatnonzero(
        dataset.labels == 0
    )

    class1_indices = np.flatnonzero(
        dataset.labels == 1
    )

    required_class0 = (
        train_samples
        + validation_samples
        + test_samples
    ) // 2

    if len(class0_indices) < required_class0:
        raise ValueError(
            "Not enough class 0 samples."
        )

    if len(class1_indices) < required_class0:
        raise ValueError(
            "Not enough class 1 samples."
        )

    rng.shuffle(class0_indices)
    rng.shuffle(class1_indices)

    train_half = train_samples // 2

    validation_half = (
        validation_samples // 2
    )

    test_half = test_samples // 2

    class0_train = class0_indices[
        :train_half
    ]

    class1_train = class1_indices[
        :train_half
    ]

    class0_validation = class0_indices[
        train_half:
        train_half + validation_half
    ]

    class1_validation = class1_indices[
        train_half:
        train_half + validation_half
    ]

    class0_test = class0_indices[
        train_half + validation_half:
        train_half + validation_half + test_half
    ]

    class1_test = class1_indices[
        train_half + validation_half:
        train_half + validation_half + test_half
    ]

    train_indices = np.concatenate(
        [
            class0_train,
            class1_train,
        ]
    )

    validation_indices = np.concatenate(
        [
            class0_validation,
            class1_validation,
        ]
    )

    test_indices = np.concatenate(
        [
            class0_test,
            class1_test,
        ]
    )

    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    rng.shuffle(test_indices)

    train = TemporalOrderDataset(
        spikes=dataset.spikes[
            train_indices
        ],
        labels=dataset.labels[
            train_indices
        ],
    )

    validation = TemporalOrderDataset(
        spikes=dataset.spikes[
            validation_indices
        ],
        labels=dataset.labels[
            validation_indices
        ],
    )

    test = TemporalOrderDataset(
        spikes=dataset.spikes[
            test_indices
        ],
        labels=dataset.labels[
            test_indices
        ],
    )

    return train, validation, test


# ============================================================================
# Dataset validation
# ============================================================================


def validate_dataset(
    dataset: TemporalOrderDataset,
    require_balanced: bool = True,
):

    spikes = dataset.spikes
    labels = dataset.labels

    if spikes.ndim != 3:
        raise AssertionError(
            "Spikes must have shape "
            "[samples, time, input_neurons]."
        )

    num_samples, duration, num_inputs = (
        spikes.shape
    )

    if num_inputs != NUM_INPUT_NEURONS:
        raise AssertionError(
            "Unexpected input neuron count."
        )

    if duration < DURATION_MS:
        raise AssertionError(
            "Unexpected simulation duration."
        )

    if len(labels) != num_samples:
        raise AssertionError(
            "Spike/label sample count mismatch."
        )

    if not np.all(
        np.isin(
            labels,
            [0, 1],
        )
    ):
        raise AssertionError(
            "Labels must be 0 or 1."
        )

    # ---------------------------------------------------------------
    # Check event spike counts.
    # ---------------------------------------------------------------

    for sample_index in range(num_samples):

        event_counts = []

        for start, end in EVENT_WINDOWS:

            count = int(
                spikes[
                    sample_index,
                    start:end + 1,
                    :,
                ].sum()
            )

            event_counts.append(count)

        if any(
            count != SPIKES_PER_EVENT
            for count in event_counts
        ):

            raise AssertionError(
                f"Sample {sample_index} "
                f"has invalid event counts: "
                f"{event_counts}"
            )

    # ---------------------------------------------------------------
    # Every sample must contain exactly 32 task spikes.
    # ---------------------------------------------------------------

    for sample_index in range(num_samples):

        task_spikes = 0

        for start, end in EVENT_WINDOWS:

            task_spikes += int(
                spikes[
                    sample_index,
                    start:end + 1,
                    :,
                ].sum()
            )

        if task_spikes != NUM_TASK_SPIKES:

            raise AssertionError(
                f"Sample {sample_index} "
                f"has {task_spikes} task spikes "
                f"instead of {NUM_TASK_SPIKES}."
            )

    # ---------------------------------------------------------------
    # Exactly eight spikes must occur outside event windows.
    # ---------------------------------------------------------------

    event_mask = np.zeros(
        duration,
        dtype=bool,
    )

    for start, end in EVENT_WINDOWS:

        event_mask[
            start:end + 1
        ] = True

    for sample_index in range(num_samples):

        total_spikes = int(
            spikes[
                sample_index
            ].sum()
        )

        event_spikes = int(
            spikes[
                sample_index,
                event_mask,
                :,
            ].sum()
        )

        distractor_spikes = (
            total_spikes
            - event_spikes
        )

        if distractor_spikes != NUM_DISTRACTOR_SPIKES:

            raise AssertionError(
                f"Sample {sample_index} "
                f"has {distractor_spikes} "
                f"distractor spikes instead of "
                f"{NUM_DISTRACTOR_SPIKES}."
            )

    # ---------------------------------------------------------------
    # Every input neuron must fire exactly once during the task
    # event windows.
    #
    # This is the critical anti-leakage validation.
    # ---------------------------------------------------------------

    task_activity = spikes[
        :,
        event_mask,
        :,
    ]

    per_neuron_counts = task_activity.sum(
        axis=1
    )

    if not np.all(
        per_neuron_counts == 1.0
    ):

        raise AssertionError(
            "Per-neuron task spike counts "
            "are not exactly one."
        )

    # ---------------------------------------------------------------
    # Both classes must exist.
    # ---------------------------------------------------------------

    class_counts = np.bincount(
        labels,
        minlength=2,
    )

    if class_counts[0] == 0:
        raise AssertionError(
            "No class 0 samples."
        )

    if class_counts[1] == 0:
        raise AssertionError(
            "No class 1 samples."
        )

    # ---------------------------------------------------------------
    # Exact class balance.
    # ---------------------------------------------------------------

    if require_balanced:

        if class_counts[0] != class_counts[1]:

            raise AssertionError(
                "Dataset is not balanced."
            )

    return True


# ============================================================================
# Temporal sequence validator
# ============================================================================


def infer_sequence(
    sample: np.ndarray,
) -> tuple[int, int, int, int]:

    sequence = []

    for start, end in EVENT_WINDOWS:

        event_activity = sample[
            start:end + 1,
            :
        ].sum(axis=0)

        active_neurons = np.flatnonzero(
            event_activity > 0
        )

        if len(active_neurons) != GROUP_SIZE:

            raise AssertionError(
                "Invalid event neuron count."
            )

        group_counts = []

        for group in INPUT_GROUPS:

            group_counts.append(
                int(
                    np.intersect1d(
                        active_neurons,
                        group,
                    ).size
                )
            )

        group_index = int(
            np.argmax(group_counts)
        )

        if group_counts[group_index] != GROUP_SIZE:

            raise AssertionError(
                "Event does not contain "
                "exactly one complete input group."
            )

        sequence.append(group_index)

    return tuple(sequence)


def validate_sequence_labels(
    dataset: TemporalOrderDataset,
):

    for sample_index in range(
        len(dataset.labels)
    ):

        sequence = infer_sequence(
            dataset.spikes[
                sample_index
            ]
        )

        label = int(
            dataset.labels[
                sample_index
            ]
        )

        if label == 0:

            if sequence not in CLASS_0_SEQUENCES:

                raise AssertionError(
                    f"Sample {sample_index} "
                    f"has class 0 but sequence "
                    f"{sequence}."
                )

        else:

            if sequence not in CLASS_1_SEQUENCES:

                raise AssertionError(
                    f"Sample {sample_index} "
                    f"has class 1 but sequence "
                    f"{sequence}."
                )

    return True


# ============================================================================
# Reproducibility
# ============================================================================


def validate_reproducibility():

    a = generate_temporal_order_dataset(
        num_samples=100,
        seed=20260915,
    )

    b = generate_temporal_order_dataset(
        num_samples=100,
        seed=20260915,
    )

    c = generate_temporal_order_dataset(
        num_samples=100,
        seed=20260916,
    )

    if not np.array_equal(
        a.spikes,
        b.spikes,
    ):

        raise AssertionError(
            "Same seed did not reproduce spikes."
        )

    if not np.array_equal(
        a.labels,
        b.labels,
    ):

        raise AssertionError(
            "Same seed did not reproduce labels."
        )

    if np.array_equal(
        a.spikes,
        c.spikes,
    ):

        raise AssertionError(
            "Different seed produced identical spikes."
        )

    return True


# ============================================================================
# Main validation
# ============================================================================


def main():

    print("=" * 78)
    print(
        "TEMPORAL ORDER TASK VALIDATION"
    )
    print("=" * 78)

    print()
    print(
        f"Samples:              1,200"
    )

    print(
        f"Duration:             {DURATION_MS} ms"
    )

    print(
        f"Input neurons:        {NUM_INPUT_NEURONS}"
    )

    print(
        f"Input groups:         {NUM_GROUPS}"
    )

    print(
        f"Group size:           {GROUP_SIZE}"
    )

    print(
        f"Sequential events:    {NUM_EVENTS}"
    )

    print(
        f"Task spikes/sample:   {NUM_TASK_SPIKES}"
    )

    print(
        f"Distractor spikes:    "
        f"{NUM_DISTRACTOR_SPIKES}"
    )

    print(
        f"Total spikes/sample:  "
        f"{TOTAL_SPIKES_PER_SAMPLE}"
    )

    print(
        "Task:                 temporal order"
    )

    print()
    print(
        "Class 0 sequences:"
    )

    for sequence in CLASS_0_SEQUENCES:

        print(
            f"    {sequence}"
        )

    print(
        "Class 1 sequences:"
    )

    for sequence in CLASS_1_SEQUENCES:

        print(
            f"    {sequence}"
        )

    print()
    print(
        "Generating dataset..."
    )

    dataset = generate_temporal_order_dataset(
        num_samples=1200,
        seed=20260915,
    )

    train, validation, test = split_dataset(
        dataset,
        train_samples=800,
        validation_samples=200,
        test_samples=200,
    )

    print()
    print(
        "Validating complete dataset..."
    )

    validate_dataset(
        dataset,
        require_balanced=True,
    )

    print("PASS")

    print()
    print(
        "Validating temporal sequences..."
    )

    validate_sequence_labels(
        dataset
    )

    print(
        "Sequence/label consistency: PASS"
    )

    print()
    print(
        "Validating train split..."
    )

    validate_dataset(
        train,
        require_balanced=True,
    )

    validate_sequence_labels(
        train
    )

    print("PASS")

    print()
    print(
        "Validating validation split..."
    )

    validate_dataset(
        validation,
        require_balanced=True,
    )

    validate_sequence_labels(
        validation
    )

    print("PASS")

    print()
    print(
        "Validating test split..."
    )

    validate_dataset(
        test,
        require_balanced=True,
    )

    validate_sequence_labels(
        test
    )

    print("PASS")

    # -----------------------------------------------------------------------
    # Class counts
    # -----------------------------------------------------------------------

    print()
    print(
        "Class counts:"
    )

    print(
        f"Complete:    "
        f"class0={int((dataset.labels == 0).sum())}, "
        f"class1={int((dataset.labels == 1).sum())}"
    )

    print(
        f"Train:       "
        f"class0={int((train.labels == 0).sum())}, "
        f"class1={int((train.labels == 1).sum())}"
    )

    print(
        f"Validation:  "
        f"class0={int((validation.labels == 0).sum())}, "
        f"class1={int((validation.labels == 1).sum())}"
    )

    print(
        f"Test:        "
        f"class0={int((test.labels == 0).sum())}, "
        f"class1={int((test.labels == 1).sum())}"
    )

    # -----------------------------------------------------------------------
    # Total spike validation
    # -----------------------------------------------------------------------

    print()
    print(
        "Checking total spike count..."
    )

    total_spikes = dataset.spikes.sum(
        axis=(1, 2)
    )

    if not np.all(
        total_spikes
        == TOTAL_SPIKES_PER_SAMPLE
    ):

        raise AssertionError(
            "Total spike count is not identical "
            "across all samples."
        )

    print(
        f"Every sample has exactly "
        f"{TOTAL_SPIKES_PER_SAMPLE} spikes: PASS"
    )

    # -----------------------------------------------------------------------
    # Per-neuron count validation
    # -----------------------------------------------------------------------

    print()
    print(
        "Checking per-neuron task counts..."
    )

    event_mask = np.zeros(
        DURATION_MS,
        dtype=bool,
    )

    for start, end in EVENT_WINDOWS:

        event_mask[
            start:end + 1
        ] = True

    task_activity = dataset.spikes[
        :,
        event_mask,
        :,
    ]

    per_neuron_counts = task_activity.sum(
        axis=1
    )

    if not np.all(
        per_neuron_counts == 1.0
    ):

        raise AssertionError(
            "Per-neuron task spike counts differ."
        )

    print(
        "Every input neuron fires exactly "
        "once in every sample: PASS"
    )

    # -----------------------------------------------------------------------
    # Class leakage check
    # -----------------------------------------------------------------------

    print()
    print(
        "Checking class-independent "
        "static spike statistics..."
    )

    class0 = dataset.labels == 0
    class1 = dataset.labels == 1

    class0_total = dataset.spikes[
        class0
    ].sum(axis=(1, 2))

    class1_total = dataset.spikes[
        class1
    ].sum(axis=(1, 2))

    if not np.all(
        class0_total
        == TOTAL_SPIKES_PER_SAMPLE
    ):

        raise AssertionError(
            "Class 0 total spike count differs."
        )

    if not np.all(
        class1_total
        == TOTAL_SPIKES_PER_SAMPLE
    ):

        raise AssertionError(
            "Class 1 total spike count differs."
        )

    print(
        "Total spike count is class-independent: PASS"
    )

    # -----------------------------------------------------------------------
    # Reproducibility
    # -----------------------------------------------------------------------

    print()
    print(
        "Checking reproducibility..."
    )

    validate_reproducibility()

    print(
        "Reproducibility: PASS"
    )

    # -----------------------------------------------------------------------
    # Final
    # -----------------------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "TEMPORAL ORDER TASK: PASS"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()