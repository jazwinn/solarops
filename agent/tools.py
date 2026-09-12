"""Telemetry fault-prediction tool wrapping `ml_pipeline`.

`TelemetryInput` is the single validated telemetry contract, reused by the
LangChain tool, the graph node and the API schemas.
"""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from ml_pipeline.inference import FaultPrediction, predict_fault


class TelemetryInput(BaseModel):
    """One PV string telemetry snapshot. Ranges reject physically impossible values."""

    model_config = ConfigDict(extra="forbid")

    string_id: str = Field(default="UNKNOWN", max_length=64, pattern=r"^[A-Za-z0-9_.:\-]+$")
    inverter_model: str = Field(default="UNKNOWN", max_length=64, pattern=r"^[A-Za-z0-9_.\-]+$")
    irradiance_wm2: float = Field(ge=0, le=1500, description="Plane-of-array irradiance, W/m2")
    ambient_temp_c: float = Field(ge=-40, le=60)
    module_temp_c: float = Field(ge=-40, le=120)
    v_mp_v: float = Field(ge=0, le=1600, description="String voltage at MPP, V")
    i_mp_a: float = Field(ge=0, le=30, description="String current at MPP, A")
    v_oc_v: float = Field(ge=0, le=1600)
    i_sc_a: float = Field(ge=0, le=30)
    panel_age_years: float = Field(ge=0, le=40)


Predictor = Callable[[dict[str, Any]], FaultPrediction]


def run_fault_prediction(telemetry: dict[str, Any], predictor: Predictor = predict_fault) -> FaultPrediction:
    """Validate telemetry and run the classifier + SHAP explainer."""
    validated = TelemetryInput.model_validate(telemetry)
    return predictor(validated.model_dump())


def _tool_fn(**telemetry: Any) -> dict[str, Any]:
    return run_fault_prediction(telemetry).model_dump()


predict_fault_tool = StructuredTool.from_function(
    func=_tool_fn,
    name="predict_pv_fault",
    description=(
        "Classify a PV string fault (Normal, Partial_Shading, Line_to_Line_Fault, Open_Circuit, "
        "Hotspot_Degradation) from electrical and thermal telemetry. Returns the predicted fault, "
        "confidence, class probabilities and the top 3 SHAP feature drivers."
    ),
    args_schema=TelemetryInput,
)
