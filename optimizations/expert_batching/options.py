"""Expert-batching knobs. Torch-free so YAML validation can import it on CPU.

YAML (per system):

    system:
      optimizations: [dispatch_combine, expert_batching]
      connector_options:
        connector_extra_config:
          mode: threshold        # lockstep (default) | threshold
          max_waves: 2           # expert passes per MoE layer (>= 2 in threshold)
          max_wait_us: 100       # straggler wait, measured from first arrival
          min_tokens: 0          # fire early once this many rows arrived (0 = off)
          min_sources: 1         # ... and at least this many Attention ranks
          max_wave_tokens: 0     # queue cap per wave (0 = unlimited)
          in_graphs: false       # also apply to CUDA-graph decode (untested)
          stats_interval_steps: 0  # log wave stats every N steps (0 = off; syncs)

A wave fires when every remaining source has arrived, or when (rows >=
min_tokens > 0 and sources >= min_sources), or when rows >= max_wave_tokens > 0,
or when max_wait_us has elapsed since the first arrival of that wave. The last wave always takes every
remaining source, so each Attention rank gets exactly one combine per layer.
"""
from dataclasses import asdict, dataclass, fields

MODES = ("lockstep", "threshold")
MAX_WAVES = 8  # batching.cu stats layout


@dataclass(frozen=True)
class BatchingOptions:
    mode: str = "lockstep"
    max_waves: int = 2
    max_wait_us: float = 100.0
    min_tokens: int = 0
    min_sources: int = 1
    max_wave_tokens: int = 0
    in_graphs: bool = False
    stats_interval_steps: int = 0

    @classmethod
    def from_mapping(cls, raw):
        raw = dict(raw or {})
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"expert_batching: unknown options {sorted(unknown)}; "
                             f"valid: {sorted(known)}")
        opts = cls(**raw)
        opts.validate()
        return opts

    def validate(self):
        def integer(name, low):
            value = getattr(self, name)
            if type(value) is not int or value < low:
                raise ValueError(f"expert_batching: {name} must be an integer >= {low}")
        if self.mode not in MODES:
            raise ValueError(f"expert_batching: mode must be one of {MODES}")
        integer("max_waves", 1)
        if self.max_waves > MAX_WAVES:
            raise ValueError(f"expert_batching: max_waves must be <= {MAX_WAVES}")
        if self.mode == "threshold" and self.max_waves < 2:
            raise ValueError("expert_batching: threshold mode needs max_waves >= 2")
        for name in ("min_tokens", "max_wave_tokens", "stats_interval_steps"):
            integer(name, 0)
        integer("min_sources", 1)
        if isinstance(self.max_wait_us, bool) or not isinstance(self.max_wait_us, (int, float)) \
                or self.max_wait_us < 0:
            raise ValueError("expert_batching: max_wait_us must be a number >= 0")
        if type(self.in_graphs) is not bool:
            raise ValueError("expert_batching: in_graphs must be boolean")

    def to_mapping(self):
        return asdict(self)

    def waves(self, graph):
        """Expert passes per layer for an eager (graph=False) or graph step."""
        if self.mode == "lockstep" or (graph and not self.in_graphs):
            return 1
        return self.max_waves
