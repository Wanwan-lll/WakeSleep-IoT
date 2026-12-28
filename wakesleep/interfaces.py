"""Public contracts for planned model components. No trained or trainable model is included."""
from typing import Protocol, Sequence

from .domains.base import IoTScenario


class GraphPrefixEncoder(Protocol):
    """Convert a network observation into a sequence of prefix vectors."""

    def encode(self, observation: IoTScenario) -> Sequence[Sequence[float]]: ...


class NullSpaceConsolidator(Protocol):
    """Consolidate a candidate update using retention examples."""

    def consolidate(self, update: object, anchors: Sequence[str]) -> object: ...


class WakeSleepAgent(Protocol):
    """Action selection and subsequent adaptation are separate operations."""

    def wake(self, observation: IoTScenario) -> dict: ...

    def sleep(self, verified_experience: Sequence[dict]) -> None: ...
