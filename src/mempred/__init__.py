"""mempred: Model-agnostic source-driven static-ledger + computation-graph + RuntimeSpec predictor."""

from .config import SUPPORTED_FRAMEWORK_PROFILES, TrainingPlan, is_valid_framework_profile
from .engine import run_prediction
from .graph_review import review_candidate
from .prediction import (PredictionContext, PreparedCandidate, prepare_prediction_context,
                         prepare_candidate, predict, predict_rank)
from .frameworks.knowledge import framework_capabilities, legal_shards
from .hardware import hardware_capabilities
from .configuration import prepare_configuration
from .framework_spec import FrameworkSpec, inspect_framework
from .facts import apply_facts, extract_facts, verify_facts
from .ast_graph import graph_from_source
from .uncertainty import analyze_uncertainty, check_release_sensitivity
from .frameworks import FrameworkProfile, get_framework_profile
from .ir import ModelGraphBuilder, ModelGraphSpec, ModuleBlock, OpNode, TensorSpec
from .report import write_prediction_bundle
from .runtime_spec import CustomRuntimeHook, ResidentBufferSpec, RuntimeSpec, ShardingRule
from .safetensors_check import (
    extract_manifest_from_safetensors,
    read_safetensors_headers,
    verify_manifest_against_safetensors,
)
from .schema import (
    DTYPE_BYTES,
    GIB,
    MIB,
    BufferSpec,
    ModelManifest,
    ParameterSpec,
    PredictionResult,
    StaticLedger,
    StaticStorageEntry,
    normalize_dtype,
)
from .snapshot_replay import replay_snapshot
from .optimizer import DeferredPeak, InvalidConfiguration, UnmodeledConfiguration, optimize_configurations
from .search import search_configurations
from .source_inspect import (
    SourceFactReport,
    TrainingScriptFactReport,
    inspect_modeling_source,
    inspect_training_script,
)
from .static_model import compute_interaction, compute_static_ledger

__all__ = [
    "BufferSpec",
    "CustomRuntimeHook",
    "DTYPE_BYTES",
    "FrameworkProfile",
    "FrameworkSpec",
    "inspect_framework",
    "apply_facts",
    "extract_facts",
    "verify_facts",
    "graph_from_source",
    "review_candidate",
    "analyze_uncertainty",
    "check_release_sensitivity",
    "search_configurations",
    "optimize_configurations",
    "InvalidConfiguration",
    "UnmodeledConfiguration",
    "DeferredPeak",
    "prepare_configuration",
    "PredictionContext",
    "PreparedCandidate",
    "prepare_prediction_context",
    "prepare_candidate",
    "predict",
    "predict_rank",
    "framework_capabilities",
    "hardware_capabilities",
    "legal_shards",
    "GIB",
    "MIB",
    "ModelGraphBuilder",
    "ModelGraphSpec",
    "ModelManifest",
    "ModuleBlock",
    "OpNode",
    "ParameterSpec",
    "PredictionResult",
    "ResidentBufferSpec",
    "RuntimeSpec",
    "SUPPORTED_FRAMEWORK_PROFILES",
    "ShardingRule",
    "SourceFactReport",
    "StaticLedger",
    "StaticStorageEntry",
    "TensorSpec",
    "TrainingPlan",
    "TrainingScriptFactReport",
    "compute_interaction",
    "compute_static_ledger",
    "extract_manifest_from_safetensors",
    "get_framework_profile",
    "inspect_modeling_source",
    "inspect_training_script",
    "is_valid_framework_profile",
    "normalize_dtype",
    "read_safetensors_headers",
    "replay_snapshot",
    "run_prediction",
    "verify_manifest_against_safetensors",
    "write_prediction_bundle",
]
