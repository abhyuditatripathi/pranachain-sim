"""Reefer event detector separating door openings, sensor faults, and compressor-off."""

from dataclasses import dataclass
from pranachain.simulator import ReeferStep


@dataclass
class DetectionResult:
    step: int
    time_h: float
    predicted_event: str  # "NONE", "DOOR_OPEN", "SENSOR_FAULT", "COMPRESSOR_OFF"
    alert: str


def detect_reefer_events(
    steps: list[ReeferStep],
    setpoint_c: float = 4.0,
    residual_thresh_c: float = 2.5,
    jump_thresh_c: float = 10.0,
    sustained_steps: int = 2,
) -> list[DetectionResult]:
    """Classify each reefer step into NONE, DOOR_OPEN, SENSOR_FAULT, or COMPRESSOR_OFF."""
    results: list[DetectionResult] = []
    prev_air = setpoint_c
    high_residual_streak = 0
    in_fault = False

    for st in steps:
        delta_air = st.supply_air_c - prev_air
        residual = st.supply_air_c - setpoint_c

        # 1. Sensor fault: unphysical step jump or out-of-range reading
        if abs(delta_air) > jump_thresh_c and not st.door_open:
            in_fault = not in_fault or (st.supply_air_c > 20.0 and delta_air > 0)
        elif in_fault and delta_air < -jump_thresh_c:
            in_fault = False

        if in_fault or st.supply_air_c < -30.0 or st.supply_air_c > 60.0:
            event = "SENSOR_FAULT"
            alert = f"SENSOR_FAULT: Unphysical supply air ({st.supply_air_c:.1f}C)"
            high_residual_streak = 0
        elif st.door_open:
            # 2. Door opening: expected transient warming while door is open
            event = "DOOR_OPEN"
            alert = f"DOOR_OPEN: Loading door open (supply {st.supply_air_c:.1f}C)"
            high_residual_streak = 0
        else:
            # 3. Compressor-off: sustained positive residual with door closed
            if residual > residual_thresh_c:
                high_residual_streak += 1
            else:
                high_residual_streak = 0

            if high_residual_streak >= sustained_steps:
                event = "COMPRESSOR_OFF"
                alert = (
                    f"COMPRESSOR_OFF: Sustained residual +{residual:.1f}C "
                    f"for {high_residual_streak} steps"
                )
            else:
                event = "NONE"
                alert = "OK"

        results.append(
            DetectionResult(
                step=st.step,
                time_h=st.time_h,
                predicted_event=event,
                alert=alert,
            )
        )
        prev_air = st.supply_air_c

    return results
