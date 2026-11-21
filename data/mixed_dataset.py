"""Deterministic optimizer-step scheduling for heterogeneous datasets."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from functools import reduce

import torch


def _integer_weight_counts(
    weights: Sequence[float], max_cycle_steps: int = 1024
) -> tuple[int, ...]:
    """Convert positive relative weights into a bounded integer cycle."""

    if not weights:
        raise ValueError("dataset weights cannot be empty")
    numeric = tuple(float(weight) for weight in weights)
    if any(not math.isfinite(weight) or weight <= 0.0 for weight in numeric):
        raise ValueError(f"dataset weights must be finite and positive, got {numeric}")
    max_cycle_steps = int(max_cycle_steps)
    if max_cycle_steps < len(numeric):
        raise ValueError(
            "max_cycle_steps must provide at least one step per source; "
            f"got {max_cycle_steps} for {len(numeric)} sources"
        )

    fractions = [
        Fraction(str(weight)).limit_denominator(max_cycle_steps)
        for weight in numeric
    ]
    common_denominator = reduce(
        math.lcm, (value.denominator for value in fractions), 1
    )
    counts = [
        value.numerator * (common_denominator // value.denominator)
        for value in fractions
    ]
    common_divisor = reduce(math.gcd, counts)
    counts = [count // common_divisor for count in counts]
    if sum(counts) <= max_cycle_steps:
        return tuple(counts)

    # Bound pathological decimal ratios while keeping every source active.
    remaining = max_cycle_steps - len(numeric)
    total_weight = sum(numeric)
    quotas = [remaining * weight / total_weight for weight in numeric]
    extras = [int(math.floor(quota)) for quota in quotas]
    unallocated = remaining - sum(extras)
    order = sorted(
        range(len(numeric)),
        key=lambda index: (quotas[index] - extras[index], numeric[index], -index),
        reverse=True,
    )
    for index in order[:unallocated]:
        extras[index] += 1
    return tuple(extra + 1 for extra in extras)


def _smooth_weighted_cycle(counts: Sequence[int]) -> tuple[int, ...]:
    """Interleave integer source counts using smooth weighted round-robin."""

    counts = tuple(int(count) for count in counts)
    if not counts or any(count < 1 for count in counts):
        raise ValueError(f"source counts must be positive, got {counts}")
    total = sum(counts)
    current = [0] * len(counts)
    schedule = []
    for _ in range(total):
        for index, count in enumerate(counts):
            current[index] += count
        selected = max(range(len(counts)), key=lambda index: current[index])
        current[selected] -= total
        schedule.append(selected)
    return tuple(schedule)


class StepScheduledMixedDataset(torch.utils.data.Dataset):
    """Select one homogeneous source for every optimizer step.

    The source depends only on the global optimizer step attached by the batch
    sampler. Consequently all DDP ranks and prefetched workers use the same
    source at a given step, even when datasets have different target-view
    widths or sampling policies.
    """

    def __init__(
        self,
        sources: Sequence[torch.utils.data.Dataset],
        names: Sequence[str],
        weights: Sequence[float] | None = None,
        block_steps: int = 1,
        max_cycle_steps: int = 1024,
    ) -> None:
        if len(sources) < 2 or len(sources) != len(names):
            raise ValueError(
                "mixed training requires at least two sources and matching names"
            )
        self.sources = tuple(sources)
        self.source_names = tuple(str(name) for name in names)
        if any(not name for name in self.source_names):
            raise ValueError("dataset source names cannot be empty")
        if len(set(self.source_names)) != len(self.source_names):
            raise ValueError(f"dataset source names must be unique: {self.source_names}")
        if any(len(source) < 1 for source in self.sources):
            raise ValueError("mixed training datasets cannot be empty")

        self.block_steps = int(block_steps)
        if self.block_steps < 1:
            raise ValueError("mixed dataset block_steps must be positive")
        if weights is None:
            weights = (1.0,) * len(self.sources)
        if len(weights) != len(self.sources):
            raise ValueError("mixed training requires one weight per source")
        self.source_weights = tuple(float(weight) for weight in weights)
        self.source_cycle_counts = _integer_weight_counts(
            self.source_weights, max_cycle_steps=max_cycle_steps
        )
        self.source_cycle = _smooth_weighted_cycle(self.source_cycle_counts)

        reference = self.sources[0]
        shared_attributes = (
            "num_context",
            "num_target_times",
            "path_points",
            "supervise_all_state_times",
        )
        for attribute in shared_attributes:
            values = [getattr(source, attribute) for source in self.sources]
            if any(value != values[0] for value in values[1:]):
                raise ValueError(
                    f"mixed datasets disagree on {attribute}: {values}"
                )
            setattr(self, attribute, getattr(reference, attribute))

        image_sizes = [tuple(source.base.image_size) for source in self.sources]
        if any(value != image_sizes[0] for value in image_sizes[1:]):
            raise ValueError(f"mixed datasets disagree on image_size: {image_sizes}")
        self.image_size = image_sizes[0]
        # Target-view widths may differ across homogeneous step-level batches.
        self.num_target_cameras = tuple(
            source.num_target_cameras for source in self.sources
        )
        self.num_scenes = sum(source.num_scenes for source in self.sources)

    def __len__(self) -> int:
        return max(len(source) for source in self.sources)

    def source_index_for_step(self, training_step: int) -> int:
        training_step = max(1, int(training_step))
        position = ((training_step - 1) // self.block_steps) % len(self.source_cycle)
        return self.source_cycle[position]

    def __getitem__(self, index):
        if isinstance(index, (tuple, list)):
            sample_index, training_step = int(index[0]), int(index[1])
            source_index = self.source_index_for_step(training_step)
            source = self.sources[source_index]
            request = (sample_index % len(source), training_step)
        else:
            sample_index = int(index)
            training_step = 1
            source_index = self.source_index_for_step(training_step)
            source = self.sources[source_index]
            request = sample_index % len(source)
        sample = source[request]
        if not isinstance(sample, Mapping):
            raise TypeError(
                f"mixed dataset sources must return mappings, got {type(sample).__name__}"
            )
        result = dict(sample)
        result["dataset_source"] = self.source_names[source_index]
        return result


class StepAlternatingMixedDataset(StepScheduledMixedDataset):
    """Backward-compatible equal-weight wrapper with the original signature."""

    def __init__(self, sources, names, block_steps: int = 1):
        super().__init__(
            sources=sources,
            names=names,
            weights=None,
            block_steps=block_steps,
        )
