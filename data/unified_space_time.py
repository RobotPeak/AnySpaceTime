"""Dataset-specific input mixtures and task-dependent, disjoint target grids."""
import math
import random
from numbers import Integral
from types import SimpleNamespace

from data.view_time_selector import SynchronizedViewTimeSelector, SparseSpaceTimeCoordinates

INPUT_MODES = ('view', 'time', 'diagonal', 'synchronized', 'asynchronous')


class UnifiedTaskSchedule:
    """Choose one mode per step, independent of rank, worker and sample RNG."""

    def __init__(self, modes=None, *, weights=None, seed=0, source='dataset'):
        self.seed, self.source = int(seed), str(source)
        self.weights = None
        if weights is not None:
            unknown = set(weights) - set(INPUT_MODES)
            if unknown:
                raise ValueError(f'Unknown input modes: {sorted(unknown)}')
            values = {mode: float(weights.get(mode, 0)) for mode in INPUT_MODES}
            if any(not math.isfinite(w) or w < 0 for w in values.values()):
                raise ValueError('Input mode weights must be finite and nonnegative')
            total = sum(values.values())
            if not math.isfinite(total) or total <= 0:
                raise ValueError('At least one input mode must have positive weight')
            self.modes = tuple(mode for mode, w in values.items() if w > 0)
            self.weights = tuple(values[mode] / total for mode in self.modes)
        else:
            # Preserve the exact old step order when using legacy cycle configs.
            self.modes = tuple(modes if modes is not None else ('view', 'time', 'diagonal'))
            if not self.modes or any(mode not in INPUT_MODES for mode in self.modes):
                raise ValueError(f'Input modes must be selected from {INPUT_MODES}')

    def sample_mode(self, rng, training_step):
        step = max(1, int(training_step))
        if self.weights is None:
            mode = self.modes[(step - 1) % len(self.modes)]
        else:
            step_rng = random.Random(f'{self.seed}:{self.source}:{step}')
            mode = step_rng.choices(self.modes, weights=self.weights, k=1)[0]
        return mode, SimpleNamespace(name='unified_controlled')


class UnifiedSpaceTimeSelector(SynchronizedViewTimeSelector):
    """Eight context images; each task chooses its own target times and views."""

    def __init__(self, *, task_targets=None, **kwargs):
        mode = kwargs.pop('context_mode', 'diagonal')
        kwargs['task'] = 'interpolation'
        super().__init__(context_mode='random', **kwargs)
        if self.num_context != 8 or self.path_points != 8:
            raise ValueError('Unified input sampling requires 8 contexts and 8 path points')
        if mode not in INPUT_MODES:
            raise ValueError(f'Unknown input mode: {mode}')
        self.context_mode = mode
        self.task_targets = {name: dict(settings) for name, settings in (task_targets or {}).items()}
        for name, settings in self.task_targets.items():
            if name not in INPUT_MODES or set(settings) - {'times', 'views', 'seen_times'}:
                raise ValueError(f'Invalid task_targets entry: {name}: {settings}')
            for key, value in settings.items():
                if isinstance(value, bool) or not isinstance(value, Integral) or value < (0 if key == 'seen_times' else 1):
                    raise ValueError(f'task_targets.{name}.{key} must be a valid integer count')
            self.target_counts(name, default_views=1)

    def target_counts(self, mode, default_views):
        if mode == 'view':
            defaults = dict(times=1, views=default_views, seen_times=1)
        elif mode == 'time':
            defaults = dict(times=self.num_target_times, views=1, seen_times=0)
        else:
            defaults = dict(times=self.num_target_times, views=default_views,
                            seen_times=self.target_context_overlap)
        counts = {**defaults, **self.task_targets.get(mode, {})}
        if counts['seen_times'] > counts['times']:
            raise ValueError(f'{mode}: seen_times cannot exceed times')
        if mode == 'view' and (counts['times'], counts['seen_times']) != (1, 1):
            raise ValueError('view requires times=1 and seen_times=1')
        if mode == 'time' and (counts['views'] != 1 or counts['seen_times'] != 0):
            raise ValueError('time requires views=1 and seen_times=0 to avoid input/target overlap')
        max_seen = 4 if mode == 'synchronized' else self.num_context
        if counts['seen_times'] > max_seen:
            raise ValueError(f'{mode}: too many seen target times (maximum {max_seen})')
        return counts

    @staticmethod
    def sample_target_times(rng, context_times, counts):
        seen = tuple(dict.fromkeys(context_times))
        unseen = [t for t in range(min(seen), max(seen) + 1) if t not in seen]
        n_seen, n_unseen = counts['seen_times'], counts['times'] - counts['seen_times']
        if n_seen > len(seen) or n_unseen > len(unseen):
            raise ValueError('Target time counts exceed the sampled context interval; reduce targets or increase span')
        selected = rng.sample(seen, n_seen) if n_seen else []
        return tuple(sorted(selected + rng.sample(unseen, n_unseen)))

    def sample(self, rng, *, num_frames, num_cameras, context_mode=None):
        mode = self.context_mode if context_mode is None else context_mode
        if mode not in INPUT_MODES or num_cameras not in (4, 8, 10):
            raise ValueError('Unified dynamic sampling supports five modes and 4, 8 or 10 cameras')
        path = self._sample_time_path(rng, num_frames)
        cameras = list(range(num_cameras))
        rng.shuffle(cameras)
        counts = self.target_counts(mode, default_views=2 if num_cameras == 10 else 1)
        # Time-only queries use the context camera, at strictly unseen times.
        heldout = (2 if num_cameras == 10 else 1) if mode == 'time' else counts['views']
        if not 1 <= heldout < num_cameras:
            raise ValueError(f'{mode}: target views must leave at least one context camera')
        available = sorted(cameras[:-heldout])
        target_cameras = tuple(sorted(cameras[-heldout:]))
        if len(available) < self.num_context:
            if not self.balanced_context_view_replacement:
                raise ValueError('Fewer than 8 context cameras requires balanced_context_view_replacement=true')
            rng.shuffle(available)
        source_cameras = tuple(available[i % len(available)] for i in range(self.num_context))
        if rng.random() < 0.5:
            source_cameras = source_cameras[::-1]
        anchor = path[rng.randrange(len(path))]
        if mode == 'view':
            context_times, target_times = (anchor,) * self.num_context, (anchor,)
        elif mode == 'time':
            source_cameras = (source_cameras[0],) * self.num_context
            target_cameras = (source_cameras[0],)
            context_times = tuple(path)
            target_times = self.sample_target_times(rng, context_times, counts)
        else:
            context_times = tuple(path)
            if mode in ('synchronized', 'asynchronous'):
                if len(available) < 2:
                    raise ValueError(f'{mode} requires at least two distinct context cameras')
                pair = rng.sample(available, 2)
                source_cameras = tuple(pair[i % 2] for i in range(self.num_context))
                if mode == 'synchronized':
                    context_times = tuple(path[i] for i in (0, 2, 5, 7) for _ in pair)
                # Asynchronous: camera 0 uses path[::2], camera 1 uses path[1::2].
            target_times = self.sample_target_times(rng, context_times, counts)
        return SparseSpaceTimeCoordinates(
            context_times=context_times, context_cameras=source_cameras,
            target_times=target_times, target_cameras=target_cameras,
            context_mode=mode, time_sampling_mode=None if mode == 'view' else self.time_sampling_mode,
        )
