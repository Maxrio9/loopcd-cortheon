"""FlashForge: Frozen-weights frontier reasoning harness for Qwen3.8-Flash-Next on TensorFold."""

from .client import TensorFoldClient, ModelCapabilities, CompletionResult
from .engine import FlashForge, ForgeConfig, ForgeResult
from .hardware import HardwareProfile, ParallelismPolicy, ScalingCurve
from .router import RouteDecision
from .stray_rescue import StrayRescueResult, rescue_stray_tool_calls, stray_rescue_enabled

__all__ = [
    "TensorFoldClient",
    "ModelCapabilities",
    "CompletionResult",
    "FlashForge",
    "ForgeConfig",
    "ForgeResult",
    "HardwareProfile",
    "ParallelismPolicy",
    "ScalingCurve",
    "RouteDecision",
    "StrayRescueResult",
    "rescue_stray_tool_calls",
    "stray_rescue_enabled",
]
