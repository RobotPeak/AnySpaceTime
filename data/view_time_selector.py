"""Selection policies for synchronized multi-camera time/view datasets.

This module deliberately returns integer coordinates only.  Dataset classes are
responsible for resolving those coordinates to files, frames, cameras and
normalized tensors.

Coordinate plane (one cell is one possible context observation)::

    time ^
         |  • random points       • time-axis: same view, varying time
         |    •       •
         |       •
         |  •---------------------> view
           view-axis: same time, varying view

The selector returns context points plus target time/view axes; it does not
decode images.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


DYNAMIC_CONTEXT_MODES = ("time", "diagonal", "ordered_cycle", "random", "synchronized")


@dataclass(frozen=True)
class ContextSamplingStage:
    """One optimizer-step interval of a context-mode curriculum."""

    name: str
    until_step: int | None
    mode_probabilities: tuple[tuple[str, float], ...]


class ContextSamplingSchedule:
    """Piecewise context-mode mixture indexed by optimizer step.

    ``until_step`` is inclusive.  The final stage must use ``null``/``None``
    so training remains defined when the total number of steps is overridden.
    Only temporal context modes are accepted: the static ``view``
    mode has a different target-time shape and therefore cannot be collated
    into the same 8-time interpolation batch.
    """

    def __init__(self, stages: Sequence[Mapping[str, object]], *, step_seed: int | None = None):
        if not stages:
            raise ValueError("context_sampling_schedule must contain at least one stage.")
        parsed: list[ContextSamplingStage] = []
        previous_until = 0
        for index, raw_stage in enumerate(stages):
            if not isinstance(raw_stage, Mapping):
                raise TypeError("Each context sampling stage must be a mapping.")
            name = str(raw_stage.get("name", f"stage_{index + 1}"))
            until_value = raw_stage.get("until_step")
            until_step = None if until_value is None else int(until_value)
            if until_step is None and index != len(stages) - 1:
                raise ValueError("Only the final context sampling stage may be open-ended.")
            if until_step is not None:
                if until_step <= previous_until:
                    raise ValueError("Stage until_step values must be strictly increasing.")
                previous_until = until_step

            raw_probabilities = raw_stage.get("mode_probabilities")
            if not isinstance(raw_probabilities, Mapping) or not raw_probabilities:
                raise ValueError(
                    f"Context sampling stage {name!r} requires mode_probabilities."
                )
            probabilities: list[tuple[str, float]] = []
            for mode, probability in raw_probabilities.items():
                mode = str(mode)
                probability = float(probability)
                if mode not in DYNAMIC_CONTEXT_MODES:
                    raise ValueError(
                        f"Scheduled context mode must be one of {DYNAMIC_CONTEXT_MODES}; "
                        f"got {mode!r}."
                    )
                if probability < 0.0:
                    raise ValueError("Context mode probabilities must be non-negative.")
                probabilities.append((mode, probability))
            probability_sum = sum(probability for _, probability in probabilities)
            if abs(probability_sum - 1.0) > 1e-6:
                raise ValueError(
                    f"Context mode probabilities for {name!r} must sum to 1, "
                    f"got {probability_sum:.8f}."
                )
            parsed.append(
                ContextSamplingStage(
                    name=name,
                    until_step=until_step,
                    mode_probabilities=tuple(probabilities),
                )
            )
        if parsed[-1].until_step is not None:
            raise ValueError("The final context sampling stage must set until_step: null.")
        self.stages = tuple(parsed)
        self.step_seed = None if step_seed is None else int(step_seed)

    def stage_for_step(self, training_step: int) -> ContextSamplingStage:
        """Return the stage active at the 1-based optimizer step."""

        training_step = max(1, int(training_step))
        for stage in self.stages:
            if stage.until_step is None or training_step <= stage.until_step:
                return stage
        raise RuntimeError("An open-ended final sampling stage is required.")

    def sample_mode(
        self, rng: random.Random, training_step: int
    ) -> tuple[str, ContextSamplingStage]:
        """Draw one context mode and return it together with its stage."""

        stage = self.stage_for_step(training_step)
        # Identical mode across ranks/workers at a step keeps state-time axes
        # collatable when synchronized and asynchronous inputs are mixed.
        if self.step_seed is not None:
            rng = random.Random(f"{self.step_seed}:{max(1, int(training_step))}")
        draw = rng.random()
        cumulative = 0.0
        for mode, probability in stage.mode_probabilities:
            cumulative += probability
            if draw < cumulative:
                return mode, stage
        # Floating-point accumulation can finish infinitesimally below 1.
        return stage.mode_probabilities[-1][0], stage


@dataclass(frozen=True)
class SparseSpaceTimeCoordinates:
    """One synchronized sparse space-time selection before image decoding.

    Example (diagonal context)::

        context = [(view=0, time=8), (view=3, time=24),
                   (view=6, time=42), (view=9, time=66)]
        target_times = [16, 32, 50, 58]       # inside [8, 66]
        target_cameras = [0, 1, 2, 4, 5, 7, 8, 9]
    """

    context_times: tuple[int, ...]
    context_cameras: tuple[int, ...]
    target_times: tuple[int, ...]
    target_cameras: tuple[int, ...]
    context_mode: str = "explicit"
    time_sampling_mode: str | None = None

    @property
    def state_times(self) -> tuple[int, ...]:
        """Sorted union of context and target times."""

        return tuple(sorted(set(self.context_times) | set(self.target_times)))

    @property
    def sampled_views(self) -> tuple[int, ...]:
        """The view-axis columns used for the complete supervision table."""

        return self.target_cameras


class SynchronizedViewTimeSelector:
    """Select context points and interpolation targets on a View x Time plane.

    Modes are intentionally small and composable:

    * ``view``: ``[(v0,t), (v1,t), ...]``; static-only;
    * ``time``: ``[(v,t0), (v,t1), ...]``;
    * ``synchronized``: two cameras at each of num_context/2 shared times;
    * ``diagonal``: ordered view/time pairs;
    * ``ordered_cycle``: repeat the ordered view axis, with a random start and
      direction (e.g. 0,1,2,3,0,1,2,3); camera IDs need not be spatially adjacent;
    * ``random``: independently sampled points on the plane.

    For the time-varying context modes, the orthogonal time sampler is
    ``equal_stride``, ``bounded_range`` or ``random_points``.  The static
    ``view`` mode uses no time sampler (``None``).
    """

    CONTEXT_MODES = ("view", *DYNAMIC_CONTEXT_MODES)
    TIME_SAMPLING_MODES = ("equal_stride", "bounded_range", "random_points")
    VIEW_SAMPLING_MODES = ("all", "random_points", "equal_stride")
    TARGET_SAMPLING_MODES = ("path_unseen", "context_overlap")
    TASKS = ("interpolation", "static")

    def __init__(
        self,
        num_context: int = 4,
        num_target_times: int = 2,
        num_target_cameras: int | None = None,
        num_sampled_views: int | None = None,
        min_time_stride: int = 1,
        max_time_stride: int = 3,
        path_points: int = 8,
        context_positions: Sequence[int] | None = None,
        target_positions: Sequence[int] | None = None,
        min_time_span: int | None = None,
        max_time_span: int | None = None,
        min_time_gap: int = 1,
        max_time_gap: int | None = None,
        time_sampling_mode: str | None = None,
        view_sampling_mode: str = "random_points",
        context_mode: str = "random",
        task: str = "interpolation",
        random_context_view_replacement: bool = False,
        balanced_context_view_replacement: bool = False,
        target_sampling_mode: str = "path_unseen",
        target_context_overlap: int = 0,
        target_noncontext: int = 0,
    ):
        self.num_context = int(num_context)
        self.num_target_times = int(num_target_times)
        if num_target_cameras is None and num_sampled_views is None:
            num_target_cameras = 4
        if num_sampled_views is not None:
            if (
                num_target_cameras is not None
                and int(num_target_cameras) != int(num_sampled_views)
            ):
                raise ValueError(
                    "num_target_cameras and num_sampled_views disagree; use "
                    "num_sampled_views for the view-axis width."
                )
            num_target_cameras = int(num_sampled_views)
        self.num_target_cameras = int(num_target_cameras)
        self.min_time_stride = int(min_time_stride)
        self.max_time_stride = int(max_time_stride)
        self.path_points = int(path_points)
        self.context_positions = (
            None if context_positions is None else tuple(int(x) for x in context_positions)
        )
        self.target_positions = (
            None if target_positions is None else tuple(int(x) for x in target_positions)
        )
        self.min_time_span = None if min_time_span is None else int(min_time_span)
        self.max_time_span = None if max_time_span is None else int(max_time_span)
        self.min_time_gap = int(min_time_gap)
        self.max_time_gap = None if max_time_gap is None else int(max_time_gap)
        self.view_sampling_mode = str(view_sampling_mode)
        self.context_mode = str(context_mode)
        self.requested_time_sampling_mode = time_sampling_mode
        if self.context_mode == "view":
            # A horizontal view-axis slice has exactly one time coordinate.
            # ``None`` is explicit here: no time sampler is consulted.
            self.time_sampling_mode = None
        elif time_sampling_mode is None:
            # Compatibility with older configs: no span meant equal stride;
            # span+min-gap without a max gap meant the old random-point policy.
            if self.min_time_span is None:
                time_sampling_mode = "equal_stride"
            elif self.max_time_gap is None:
                time_sampling_mode = "random_points"
            else:
                time_sampling_mode = "bounded_range"
            self.time_sampling_mode = time_sampling_mode
        else:
            self.time_sampling_mode = str(time_sampling_mode)
        self.task = str(task)
        self.target_sampling_mode = str(target_sampling_mode)
        self.target_context_overlap = int(target_context_overlap)
        self.target_noncontext = int(target_noncontext)
        self.random_context_view_replacement = bool(
            random_context_view_replacement
        )
        self.balanced_context_view_replacement = bool(
            balanced_context_view_replacement
        )
        self._validate_configuration()

    def _validate_configuration(self) -> None:
        if self.num_context < 1:
            raise ValueError("num_context must be positive.")
        if self.num_context > self.path_points:
            raise ValueError("num_context must not exceed path_points.")
        if self.target_sampling_mode not in self.TARGET_SAMPLING_MODES:
            raise ValueError(
                f"target_sampling_mode must be one of {self.TARGET_SAMPLING_MODES}."
            )
        if self.target_sampling_mode == "path_unseen":
            if not 1 <= self.num_target_times <= self.path_points:
                raise ValueError("num_target_times must lie in [1, path_points].")
            if self.target_context_overlap != 0 or self.target_noncontext != 0:
                raise ValueError(
                    "target overlap counts are only valid with "
                    "target_sampling_mode='context_overlap'."
                )
        else:
            if self.target_context_overlap < 1 or self.target_noncontext < 1:
                raise ValueError(
                    "context_overlap sampling requires positive overlap and "
                    "non-context counts."
                )
            if self.num_target_times != (
                self.target_context_overlap + self.target_noncontext
            ):
                raise ValueError(
                    "num_target_times must equal target_context_overlap + "
                    "target_noncontext."
                )
            if self.target_context_overlap > self.num_context:
                raise ValueError("target_context_overlap exceeds num_context.")
            if self.target_positions is not None:
                raise ValueError(
                    "target_positions is incompatible with context_overlap sampling."
                )
        if self.min_time_stride < 1 or self.max_time_stride < self.min_time_stride:
            raise ValueError("Invalid min/max time stride.")
        if self.path_points < 2:
            raise ValueError("path_points must be at least 2.")
        if self.num_target_cameras < 1:
            raise ValueError("num_sampled_views must be positive.")
        if self.min_time_gap < 1:
            raise ValueError("min_time_gap must be positive.")
        if (self.min_time_span is None) != (self.max_time_span is None):
            raise ValueError("Provide both min_time_span and max_time_span.")
        if self.context_mode not in self.CONTEXT_MODES:
            raise ValueError(
                f"context_mode must be one of {self.CONTEXT_MODES}, got "
                f"{self.context_mode!r}."
            )
        if self.task not in self.TASKS:
            raise ValueError(f"task must be one of {self.TASKS}, got {self.task!r}.")
        if self.view_sampling_mode not in self.VIEW_SAMPLING_MODES:
            raise ValueError(
                f"view_sampling_mode must be one of {self.VIEW_SAMPLING_MODES}."
            )
        if self.context_mode == "view":
            if self.requested_time_sampling_mode is not None:
                raise ValueError(
                    "view context mode requires time_sampling_mode=None; it has "
                    "one static time and does not call a time sampler."
                )
            if self.min_time_span is not None or self.max_time_gap is not None:
                raise ValueError(
                    "view context mode must not configure time span/gap bounds."
                )
            if self.task != "static":
                raise ValueError(
                    "view context mode has zero temporal support and is only valid "
                    "for task='static'."
                )
            if self.num_target_times != 1:
                raise ValueError(
                    "Static view mode requires num_target_times=1 because its "
                    "interpolation interval contains one time only."
                )
        elif self.task != "interpolation":
            raise ValueError(
                "Temporal context modes currently require "
                "task='interpolation'."
            )
        else:
            self._validate_time_sampling_configuration()
            if self.num_context < 2:
                raise ValueError("Interpolation requires at least two contexts.")
            if self.target_sampling_mode == "context_overlap":
                if self.time_sampling_mode == "equal_stride":
                    minimum_span = (self.path_points - 1) * self.min_time_stride
                else:
                    minimum_span = self.min_time_span
                minimum_candidates = minimum_span + 1 - self.num_context
                if minimum_candidates < self.target_noncontext:
                    raise ValueError(
                        "The minimum temporal span leaves too few non-context "
                        "integer frames inside the context interval: need "
                        f"{self.target_noncontext}, guarantee {minimum_candidates}."
                    )
            if self.context_mode == "synchronized":
                self._validate_synchronized_context()

    def _validate_synchronized_context(self) -> None:
        if self.num_context < 4 or self.num_context % 2:
            raise ValueError("synchronized requires an even num_context >= 4.")
        if self.num_target_cameras < 2:
            raise ValueError("synchronized requires at least two sampled cameras.")
        if self.context_positions is not None:
            raise ValueError("synchronized does not accept explicit context_positions.")
        if self.target_context_overlap > self.num_context // 2:
            raise ValueError("synchronized overlap exceeds its unique context times.")

    def _validate_time_sampling_configuration(self) -> None:
        if self.time_sampling_mode not in self.TIME_SAMPLING_MODES:
            raise ValueError(
                f"time_sampling_mode must be one of {self.TIME_SAMPLING_MODES}."
            )
        if self.time_sampling_mode == "equal_stride":
            if self.min_time_span is not None:
                raise ValueError(
                    "equal_stride must not also configure min/max_time_span."
                )
            return
        if self.min_time_span is None:
            raise ValueError(
                f"{self.time_sampling_mode} requires min/max_time_span."
            )
        if self.min_time_span > self.max_time_span:
            raise ValueError("min_time_span must not exceed max_time_span.")
        minimum_required = (self.path_points - 1) * self.min_time_gap
        if self.min_time_span < minimum_required:
            raise ValueError(
                f"min_time_span must be at least {minimum_required} for "
                f"{self.path_points} points with min_time_gap={self.min_time_gap}."
            )
        if self.time_sampling_mode == "bounded_range":
            if self.max_time_gap is None:
                raise ValueError("bounded_range requires max_time_gap.")
            if self.max_time_gap < self.min_time_gap:
                raise ValueError("max_time_gap must be at least min_time_gap.")
            maximum_allowed = (self.path_points - 1) * self.max_time_gap
            if self.max_time_span > maximum_allowed:
                raise ValueError(
                    f"max_time_span must be at most {maximum_allowed} for "
                    f"max_time_gap={self.max_time_gap}."
                )

    def sample(
        self,
        rng: random.Random,
        num_frames: int,
        num_cameras: int,
        context_mode: str | None = None,
    ) -> SparseSpaceTimeCoordinates:
        """Return one raw selection using the supplied RNG and domain size."""

        selected_context_mode = self.context_mode if context_mode is None else str(context_mode)
        if selected_context_mode not in self.CONTEXT_MODES:
            raise ValueError(
                f"context_mode must be one of {self.CONTEXT_MODES}, got "
                f"{selected_context_mode!r}."
            )
        if selected_context_mode == "view":
            if self.task != "static":
                raise ValueError("view context mode is only valid for task='static'.")
            if self.num_target_times != 1:
                raise ValueError("Static view mode requires num_target_times=1.")
        elif self.task != "interpolation":
            raise ValueError(
                "Temporal context modes require task='interpolation'."
            )

        if selected_context_mode != "view" and num_frames < self.path_points:
            raise ValueError("num_frames must be at least path_points.")
        if not 1 <= self.num_target_cameras <= num_cameras:
            raise ValueError("num_sampled_views exceeds the available cameras.")
        sampled_views = self._sample_views(rng, num_cameras)
        if selected_context_mode in ("view", "diagonal") and self.num_context > len(sampled_views):
            raise ValueError(
                f"{selected_context_mode} context mode requires unique cameras, but "
                "num_context exceeds the sampled view axis."
            )
        if (
            selected_context_mode == "random"
            and not self.random_context_view_replacement
            and not self.balanced_context_view_replacement
            and self.num_context > len(sampled_views)
        ):
            raise ValueError("Random context cameras without replacement do not fit.")

        if selected_context_mode == "view":
            # A pure view-axis context has t_min == t_max, so it cannot
            # support temporal interpolation; validation restricts it to static.
            anchor_time = rng.randrange(num_frames)
            context_times = (anchor_time,) * self.num_context
            target_times = (anchor_time,)
        else:
            # For interpolation, path[0] and path[-1] become temporal anchors;
            # target positions are selected from the same closed interval.
            path = self._sample_time_path(rng, num_frames)
            if selected_context_mode == "synchronized":
                self._validate_synchronized_context()
                count = self.num_context // 2
                positions = (0, *sorted(rng.sample(range(1, self.path_points - 1), count - 2)),
                             self.path_points - 1)
                context_positions = tuple(position for position in positions for _ in range(2))
            else:
                context_positions = self._sample_context_positions(rng)
            context_times = tuple(path[position] for position in context_positions)
            if self.target_sampling_mode == "context_overlap":
                target_times = self._sample_context_overlap_targets(rng, context_times)
            else:
                target_positions = self._sample_target_positions(rng, context_positions)
                target_times = tuple(path[position] for position in target_positions)

        context_cameras = self._sample_context_cameras(
            rng, sampled_views, selected_context_mode
        )
        # Full supervision uses every column of the sampled view axis.  This
        # The sampled view axis itself is the complete supervision view set.
        target_cameras = sampled_views
        if self.task == "interpolation" and any(
            time < min(context_times) or time > max(context_times)
            for time in target_times
        ):
            raise RuntimeError("Selector produced an extrapolating target time.")
        return SparseSpaceTimeCoordinates(
            context_times=context_times,
            context_cameras=context_cameras,
            target_times=target_times,
            target_cameras=target_cameras,
            context_mode=selected_context_mode,
            time_sampling_mode=self.time_sampling_mode,
        )

    def _sample_time_path(self, rng: random.Random, num_frames: int) -> tuple[int, ...]:
        if self.time_sampling_mode == "equal_stride":
            stride = rng.randint(self.min_time_stride, self.max_time_stride)
            gaps = [stride] * (self.path_points - 1)
            span = sum(gaps)
        else:
            span = rng.randint(self.min_time_span, self.max_time_span)
            if self.time_sampling_mode == "bounded_range":
                gaps = self._sample_bounded_gaps(rng, span)
            else:
                gaps = self._sample_random_point_gaps(rng, span)

        max_start = num_frames - 1 - span
        if max_start < 0:
            raise ValueError("The requested temporal window exceeds the sequence.")
        start = rng.randint(0, max_start)
        path = [start]
        for gap in gaps:
            path.append(path[-1] + gap)
        return tuple(path)

    def _sample_bounded_gaps(self, rng: random.Random, span: int) -> list[int]:
        """Random feasible gaps whose exact sum is span and whose bounds are strict."""

        gap_count = self.path_points - 1
        remaining = span
        gaps = []
        for index in range(gap_count):
            slots_left = gap_count - index - 1
            lower = max(
                self.min_time_gap,
                remaining - slots_left * self.max_time_gap,
            )
            upper = min(
                self.max_time_gap,
                remaining - slots_left * self.min_time_gap,
            )
            gap = rng.randint(lower, upper)
            gaps.append(gap)
            remaining -= gap
        # Construction is sequential; shuffle removes a preference for any
        # absolute position on the time path while preserving sum and bounds.
        rng.shuffle(gaps)
        return gaps

    def _sample_random_point_gaps(self, rng: random.Random, span: int) -> list[int]:
        """Uniform weak composition above min-gap; no explicit maximum gap."""

        gap_count = self.path_points - 1
        extra = span - gap_count * self.min_time_gap
        # Stars-and-bars: a uniform composition of ``extra`` into gap_count
        # non-negative parts corresponds to random internal points with fixed
        # endpoints and a guaranteed minimum adjacent distance.
        bars = sorted(rng.sample(range(extra + gap_count - 1), gap_count - 1))
        parts = []
        previous = -1
        for bar in bars:
            parts.append(bar - previous - 1)
            previous = bar
        parts.append(extra + gap_count - 2 - previous)
        return [self.min_time_gap + part for part in parts]

    def _sample_views(self, rng: random.Random, num_cameras: int) -> tuple[int, ...]:
        if self.view_sampling_mode == "all":
            return tuple(range(num_cameras))
        if self.view_sampling_mode == "random_points":
            return tuple(sorted(rng.sample(range(num_cameras), self.num_target_cameras)))
        if self.num_target_cameras == 1:
            return (rng.randrange(num_cameras),)
        positions = {
            round(index * (num_cameras - 1) / (self.num_target_cameras - 1))
            for index in range(self.num_target_cameras)
        }
        if len(positions) != self.num_target_cameras:
            raise ValueError("equal_stride view sampling cannot produce unique views.")
        return tuple(sorted(positions))

    def _sample_context_cameras(
        self,
        rng: random.Random,
        sampled_views: tuple[int, ...],
        context_mode: str | None = None,
    ) -> tuple[int, ...]:
        context_mode = self.context_mode if context_mode is None else context_mode
        if context_mode == "time":
            camera = rng.choice(sampled_views)
            return (camera,) * self.num_context
        if context_mode == "synchronized":
            cameras = tuple(rng.sample(sampled_views, 2))
            return cameras * (self.num_context // 2)
        if context_mode == "diagonal":
            cameras = sorted(rng.sample(sampled_views, self.num_context))
            if rng.random() < 0.5:
                cameras.reverse()
            return tuple(cameras)
        if context_mode == "ordered_cycle":
            # This is a discrete camera traversal, not an assumed continuous
            # physical trajectory. Each complete cycle visits every sampled
            # camera once; random phase/direction avoids one fixed assignment
            # of cameras to relative time positions.
            start = rng.randrange(len(sampled_views))
            direction = rng.choice((-1, 1))
            return tuple(
                sampled_views[(start + direction * index) % len(sampled_views)]
                for index in range(self.num_context)
            )
        if context_mode == "random" and self.balanced_context_view_replacement:
            repeats = (self.num_context + len(sampled_views) - 1) // len(sampled_views)
            cameras = list(sampled_views) * repeats
            rng.shuffle(cameras)
            return tuple(cameras[: self.num_context])
        if context_mode == "random" and self.random_context_view_replacement:
            return tuple(rng.choice(sampled_views) for _ in range(self.num_context))
        return tuple(rng.sample(sampled_views, self.num_context))

    def _sample_context_positions(self, rng: random.Random) -> tuple[int, ...]:
        if self.context_positions is None:
            if self.num_context == self.path_points:
                return tuple(range(self.path_points))
            if self.num_context == 1:
                return (rng.randrange(self.path_points),)
            if self.num_context == 4:
                # Preserve the original four-context distribution exactly.
                early_position = rng.choice(range(1, self.path_points // 2))
                late_position = rng.choice(
                    range(self.path_points // 2, self.path_points - 1)
                )
                return (0, early_position, late_position, self.path_points - 1)
            internal = rng.sample(range(1, self.path_points - 1), self.num_context - 2)
            return (0, *sorted(internal), self.path_points - 1)
        positions = self.context_positions
        if len(positions) != self.num_context or len(set(positions)) != self.num_context:
            raise ValueError("context_positions must contain num_context unique entries.")
        if min(positions) < 0 or max(positions) >= self.path_points:
            raise ValueError("context_positions lie outside the sampled path.")
        if positions[0] != 0 or positions[-1] != self.path_points - 1:
            raise ValueError("context_positions must include the first and last path points.")
        return positions

    def _sample_context_overlap_targets(
        self, rng: random.Random, context_times: tuple[int, ...]
    ) -> tuple[int, ...]:
        """Mix context-time identity targets with unseen in-range frame times."""

        unique_times = tuple(dict.fromkeys(context_times))
        overlap_times = rng.sample(unique_times, self.target_context_overlap)
        context_set = set(context_times)
        noncontext_candidates = [
            time
            for time in range(min(context_times), max(context_times) + 1)
            if time not in context_set
        ]
        if len(noncontext_candidates) < self.target_noncontext:
            raise RuntimeError(
                "Sampled context interval does not contain enough non-context frames: "
                f"need {self.target_noncontext}, found {len(noncontext_candidates)}."
            )
        noncontext_times = rng.sample(noncontext_candidates, self.target_noncontext)
        return tuple(sorted((*overlap_times, *noncontext_times)))

    def _sample_target_positions(
        self, rng: random.Random, context_positions: tuple[int, ...]
    ) -> tuple[int, ...]:
        if self.target_positions is not None:
            positions = self.target_positions
            if len(positions) != self.num_target_times or len(set(positions)) != self.num_target_times:
                raise ValueError("target_positions must contain num_target_times unique entries.")
            if min(positions) < 0 or max(positions) >= self.path_points:
                raise ValueError("target_positions lie outside the sampled path.")
            return tuple(sorted(positions))
        if self.num_target_times == self.path_points:
            return tuple(range(self.path_points))
        unseen_positions = [
            position for position in range(self.path_points) if position not in context_positions
        ]
        if self.num_target_times > len(unseen_positions):
            raise ValueError(
                "Partial target sampling cannot request more unseen times than "
                "the path leaves after choosing contexts."
            )
        return tuple(sorted(rng.sample(unseen_positions, self.num_target_times)))


def sample_space_time_coordinates(
    rng: random.Random,
    num_context: int = 4,
    num_target_times: int = 2,
    num_target_cameras: int = 4,
    num_sampled_views: int | None = None,
    min_time_stride: int = 1,
    max_time_stride: int = 3,
    path_points: int = 8,
    context_positions: Sequence[int] | None = None,
    target_positions: Sequence[int] | None = None,
    min_time_span: int | None = None,
    max_time_span: int | None = None,
    min_time_gap: int = 1,
    max_time_gap: int | None = None,
    time_sampling_mode: str | None = None,
    view_sampling_mode: str = "random_points",
    num_frames: int = 81,
    num_cameras: int = 10,
    context_mode: str = "random",
    task: str = "interpolation",
    random_context_view_replacement: bool = False,
    balanced_context_view_replacement: bool = False,
    target_sampling_mode: str = "path_unseen",
    target_context_overlap: int = 0,
    target_noncontext: int = 0,
) -> SparseSpaceTimeCoordinates:
    """Compatibility functional interface around the View-Time selector."""

    selector = SynchronizedViewTimeSelector(
        num_context=num_context,
        num_target_times=num_target_times,
        num_target_cameras=num_target_cameras,
        num_sampled_views=num_sampled_views,
        min_time_stride=min_time_stride,
        max_time_stride=max_time_stride,
        path_points=path_points,
        context_positions=context_positions,
        target_positions=target_positions,
        min_time_span=min_time_span,
        max_time_span=max_time_span,
        min_time_gap=min_time_gap,
        max_time_gap=max_time_gap,
        time_sampling_mode=time_sampling_mode,
        view_sampling_mode=view_sampling_mode,
        context_mode=context_mode,
        task=task,
        random_context_view_replacement=random_context_view_replacement,
        balanced_context_view_replacement=balanced_context_view_replacement,
        target_sampling_mode=target_sampling_mode,
        target_context_overlap=target_context_overlap,
        target_noncontext=target_noncontext,
    )
    return selector.sample(rng, num_frames=num_frames, num_cameras=num_cameras)


# Backward-compatible name used by the first version of the refactor.
RandomSynchronizedViewTimeSelector = SynchronizedViewTimeSelector
