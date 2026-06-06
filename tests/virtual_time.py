"""Deterministic virtual-time execution for timing-coupled async tests.

Voice tests drive the agent through fake STT/TTS/VAD/audio components in *real* wall-clock
time: the agent's endpointing, interruption timeouts and audio play-out clock all schedule
against the event loop and measure durations with ``time.time()`` / ``time.perf_counter()``.
That makes the suite sensitive to scheduler jitter -- a shared event loop, or a slow/contended
CI runner, perturbs the relative timing and the count assertions race.

A test marked ``@pytest.mark.virtual_time`` runs instead on an `async_solipsism` event loop,
whose clock only advances when the loop goes idle (it jumps straight to the next scheduled
timer). No real time passes, so a 30-second scripted conversation completes in microseconds and,
crucially, *deterministically* -- the order of timer firings is fixed by their scheduled times,
not by who won a CPU slice.

`async_solipsism` only virtualizes ``loop.time()`` (what `asyncio.sleep`/`call_later` read). The
agent and fakes also read wall time directly, so :func:`_virtual_wall_clock` additionally points
``time.time()`` / ``time.perf_counter()`` at the running loop's virtual clock *for the duration of
the marked test only* -- a scoped patch, so no global state leaks between tests.

Wiring (conftest.py re-exports these so pytest discovers them):
- :func:`event_loop_policy` is pytest-asyncio's override point for the loop a test runs on; it
  returns the solipsism policy for marked tests and the default policy otherwise (so non-marked
  tests behave exactly as before).
- :func:`_virtual_wall_clock` is autouse; a no-op unless the test carries the marker. It patches
  the ``time`` module for inline reads and, for ``Field(default_factory=time.time)`` references
  captured at import (which a module patch cannot reach), rewrites the validators in place via
  :func:`_patch_model_factories` so ``created_at`` timestamps also run on virtual time.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable, Iterator, Mapping
from typing import Any
from unittest import mock

import async_solipsism
import pytest

# A fixed, realistic wall-clock base so patched ``time.time()`` still looks like a real epoch.
# Only differences are ever asserted under virtual time, so the exact value is irrelevant.
_WALL_CLOCK_EPOCH = 1_700_000_000.0

# The real clocks, captured at import. Used both as the fallback for the dispatchers below and as
# the signature for discovering which captured ``default_factory`` references to redirect.
_REAL_TIME = time.time
_REAL_PERF = time.perf_counter


# Smallest separation between two reads at the same loop instant. Real wall-clock reads always
# advance a little, which is what gives synchronously-created items distinct ``created_at`` and
# thus a stable order; the autojump loop's clock does not move between reads within one tick, so we
# add this epsilon to keep reads strictly increasing. Tiny enough that accumulation across a test
# stays far below any timing assertion's tolerance.
_TICK_EPSILON = 1e-6

# The real clocks, captured at import (before any patch is installed) so the fallbacks below can
# hand back true wall time to callers that aren't running on the virtual loop.
_REAL_TIME = time.time
_REAL_PERF = time.perf_counter

_last_now = 0.0
_last_perf = 0.0


def _monotonic(value: float, last: float) -> float:
    return value if value > last else last + _TICK_EPSILON


def _virtual_loop() -> async_solipsism.EventLoop | None:
    """The async-solipsism loop driving the current call, or None.

    Returns None when there is no running loop (e.g. a background thread such as the OpenTelemetry
    metrics exporter) or the running loop is an ordinary real one. The clock patch lives on the
    ``time`` module process-wide for the duration of a virtual-time test, so it is reachable from
    any thread; only callers actually on the virtual loop should see virtual time -- everyone else
    must get the real wall clock, otherwise a stray read freezes at the epoch (which, for the
    metrics exporter, stamps batches with a 2023 timestamp the gateway then rejects).
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    return loop if isinstance(loop, async_solipsism.EventLoop) else None


def _now() -> float:
    global _last_now
    loop = _virtual_loop()
    if loop is None:
        return _REAL_TIME()
    _last_now = _monotonic(_WALL_CLOCK_EPOCH + loop.time(), _last_now)
    return _last_now


def _perf() -> float:
    global _last_perf
    loop = _virtual_loop()
    if loop is None:
        return _REAL_PERF()
    _last_perf = _monotonic(loop.time(), _last_perf)
    return _last_perf


# Maps a captured real clock to its virtual replacement. A model field built with
# ``Field(default_factory=time.time)`` captures the bare ``time.time`` at import; patching the
# ``time`` module later cannot reach that captured reference, so :func:`_patch_model_factories`
# rewrites it in the validator instead.
_VIRTUAL_FOR = {_REAL_TIME: _now, _REAL_PERF: _perf}


def is_virtual_time(node: pytest.Item) -> bool:
    return (
        node.get_closest_marker("virtual_time") is not None
        and node.get_closest_marker("real_time") is None
    )


def _to_plain(obj: Any) -> Any:
    """Materialize a (possibly lazy ``MockCoreSchema``) core schema into a fresh plain dict tree.

    pydantic exposes ``__pydantic_core_schema__`` as a ``Mapping`` proxy whose ``deepcopy`` stays
    a proxy, but ``SchemaValidator`` needs real dicts. Rebuilding every mapping/list also gives an
    independent copy we can edit without touching the class's schema.
    """
    if isinstance(obj, Mapping):
        return {k: _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_plain(v) for v in obj]
    return obj


def _model_node(schema: dict[str, Any]) -> dict[str, Any]:
    """Descend ``definitions`` / validator wrappers to the ``model`` node holding the fields."""
    node = schema
    while node.get("type") != "model":
        node = node["schema"]
    return node


# Built once, lazily: ``model -> (patched_validator, original_validator)``. The patched validator
# is invariant across tests (its ``default_factory`` is ``_now``, which resolves the running loop
# at call time), so we pay the schema-edit + validator construction a single time and then only
# swap references per test.
_PATCHED: dict[type, tuple[Any, Any]] = {}


def _build_patch_cache() -> None:
    """Construct, once, a virtual-clock validator for every model with a captured real clock."""
    if _PATCHED:
        return
    from pydantic_core import SchemaValidator

    for model, fields in _discover_factory_patches().items():
        schema = _to_plain(model.__pydantic_core_schema__)
        node = _model_node(schema)
        field_schemas = node["schema"]["fields"]
        for name, factory in fields.items():
            field_schemas[name]["schema"]["default_factory"] = factory
        # _use_prebuilt=False forces a build from our edited schema instead of reusing the
        # validator cached on the class.
        patched = SchemaValidator(schema, node.get("config"), _use_prebuilt=False)
        _PATCHED[model] = (patched, model.__pydantic_validator__)


@contextlib.contextmanager
def _patched_model_clocks() -> Iterator[None]:
    """Swap every captured-clock model onto its virtual-clock validator, then restore.

    All such models move together so ``created_at``-ordered structures (e.g. ``ChatContext``,
    which inserts by ``created_at``) stay consistent -- a partial swap would interleave virtual
    and real timestamps and scramble item order. The per-test cost is just the reference swaps.
    """
    _build_patch_cache()
    try:
        for model, (patched, _original) in _PATCHED.items():
            model.__pydantic_validator__ = patched  # type: ignore[attr-defined]
        yield
    finally:
        for model, (_patched, original) in _PATCHED.items():
            model.__pydantic_validator__ = original  # type: ignore[attr-defined]


def _discover_factory_patches() -> dict[type, dict[str, Callable[[], Any]]]:
    """Find every pydantic model field whose ``default_factory`` is a real clock, grouped by model.

    Self-maintaining: any new event/chat-context model with a ``default_factory=time.time`` field
    is picked up automatically, no registry to update. Imported lazily so importing this module
    stays cheap and free of livekit import-order constraints.
    """
    from pydantic import BaseModel

    from livekit.agents.inference import interruption
    from livekit.agents.llm import chat_context
    from livekit.agents.voice import events

    patches: dict[type, dict[str, Callable[[], Any]]] = {}
    for module in (events, chat_context, interruption):
        for obj in vars(module).values():
            if not (isinstance(obj, type) and issubclass(obj, BaseModel)):
                continue
            fields = {
                name: _VIRTUAL_FOR[info.default_factory]  # type: ignore[index]
                for name, info in obj.model_fields.items()
                if info.default_factory in _VIRTUAL_FOR
            }
            if fields:
                patches[obj] = fields
    return patches


# Sub-tick ordering granularity. async_solipsism's clock jumps straight onto the next scheduled
# time, so two timers due at the same virtual instant fire in asyncio's heap order (which reflects
# heap structure, not scheduling order) -- and that can invert the order real time would produce
# for causally-ordered-but-simultaneous events. We give each timer a strictly increasing
# sub-microsecond nudge so same-instant timers fire in *scheduling* (FIFO) order, matching the
# causal order real wall-clock produces. The nudge needs a finer clock resolution than the default
# 1e-6 to be representable; accumulation across a test stays far below any timing tolerance.
_TIE_BREAK = 1e-9
_FINE_RESOLUTION = 1e-12


class _DeterministicLoop(async_solipsism.EventLoop):
    """An `async_solipsism` loop that breaks same-instant timer ties by scheduling order."""

    def __init__(self) -> None:
        super().__init__()
        from async_solipsism.selector import Clock

        clock = Clock(resolution=_FINE_RESOLUTION)
        self._selector.clock = clock
        self._clock_resolution = clock.resolution
        self._EventLoop__clock = clock  # the private copy EventLoop.time() reads  # noqa: SLF001
        self._tie_seq = 0

    def call_at(self, when: float, callback: Any, *args: Any, **kwargs: Any) -> Any:
        self._tie_seq += 1
        return super().call_at(when + self._tie_seq * _TIE_BREAK, callback, *args, **kwargs)


class _DeterministicPolicy(async_solipsism.EventLoopPolicy):
    def new_event_loop(self) -> async_solipsism.EventLoop:
        return _DeterministicLoop()


@pytest.fixture
def event_loop_policy(request: pytest.FixtureRequest) -> asyncio.AbstractEventLoopPolicy:
    """Loop policy pytest-asyncio builds the test loop from.

    Virtual-time tests get an `async_solipsism` loop (autojumping virtual clock); everything else
    gets the default policy, i.e. exactly what pytest-asyncio would use without this override, so
    non-marked tests are unaffected. ``real_time`` opts a test out even under a module-level mark.
    """
    if is_virtual_time(request.node):
        return _DeterministicPolicy()
    return asyncio.DefaultEventLoopPolicy()


@pytest.fixture(autouse=True)
def _virtual_wall_clock(request: pytest.FixtureRequest) -> Iterator[None]:
    """Point wall-clock reads at the running loop's virtual clock for a ``virtual_time`` test.

    No-op unless the test is marked ``virtual_time``. Two kinds of reads are covered:

    - inline ``time.time()`` / ``time.perf_counter()`` -- redirected by patching the ``time``
      module (these re-read the attribute at call time, so a scoped patch reaches them);
    - ``default_factory=time.time`` captured on event/chat-context models at import -- redirected
      by :func:`_patched_model_clocks`, since a module patch cannot reach a captured reference.

    Both resolve the loop at call time, so reads inside the loop see virtual time while any stray
    read from outside it (no running loop) falls back to a stable constant. Scoped to the test.
    """
    if not is_virtual_time(request.node):
        yield
        return

    # Reset the monotonic watermarks: each test runs on a fresh loop whose clock restarts near 0,
    # so a watermark left from a previous test would force every read into the epsilon branch.
    global _last_now, _last_perf
    _last_now = _last_perf = 0.0

    with (
        mock.patch.object(time, "time", _now),
        mock.patch.object(time, "perf_counter", _perf),
        _patched_model_clocks(),
    ):
        yield


def register_marker(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "virtual_time: run the test on a deterministic autojumping virtual-time event loop.",
    )
    config.addinivalue_line(
        "markers",
        "real_time: opt a test out of a module-level virtual_time mark (runs on the real loop).",
    )
