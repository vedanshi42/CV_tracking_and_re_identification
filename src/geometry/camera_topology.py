"""Optional camera travel-time constraints for cross-camera matching."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TransitionDecision:
    allowed: bool
    reason: str


class CameraTopology:
    """Validate configured directional camera transitions without hardcoding a layout."""

    def __init__(self, transitions: list[dict] | None = None):
        self._transitions = {}
        for transition in transitions or []:
            source = transition.get("from_camera")
            destination = transition.get("to_camera")
            if not source or not destination:
                raise ValueError("Topology transitions require from_camera and to_camera")
            minimum = float(transition.get("min_seconds", 0.0))
            maximum = float(transition.get("max_seconds", float("inf")))
            if minimum < 0 or maximum < minimum:
                raise ValueError("Invalid topology transition time range")
            self._transitions[(source, destination)] = (minimum, maximum)

    def validate(self, source_camera: str, destination_camera: str, elapsed_seconds: float) -> TransitionDecision:
        if source_camera == destination_camera:
            return TransitionDecision(True, "same camera")
        limits = self._transitions.get((source_camera, destination_camera))
        if limits is None:
            return TransitionDecision(True, "no topology constraint configured")
        minimum, maximum = limits
        # Allow tiny clock/thread skew up to 0.25s between concurrent live readers.
        adjusted = 0.0 if -0.25 <= elapsed_seconds < 0.0 else elapsed_seconds
        if minimum <= adjusted <= maximum:
            return TransitionDecision(True, "transition time is within configured range")
        return TransitionDecision(False, f"transition requires {minimum:g}-{maximum:g} seconds (got {elapsed_seconds:.2f}s)")
