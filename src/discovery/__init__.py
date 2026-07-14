from .path_discovery import discover_paths
from .path_discovery_engine import DiscoveryConfig, PathDiscoveryEngine
from .profile_path_discovery import discover_profile_paths
from .constrained_path_optimization import (
    DEFAULT_PAIR_COSTS,
    PairCostSchedule,
    optimize_paths_constrained,
    optimize_paths_joint_trmbid,
    optimize_profile_paths_constrained,
    optimize_profile_paths_joint_trmbid,
)
from .role_inference import infer_roles
from .numerical_probing import edge_signature_records, equation_signature_records, variable_signature_records
from .path_sensitivity import block_jacobian, closure_residual_sensitivity, schur_outer_sensitivity
from .bp_equivalence import check_bp_equivalence
from .rr_equivalence import check_rr_equivalence

__all__ = [
    "discover_paths",
    "discover_profile_paths",
    "DiscoveryConfig",
    "PathDiscoveryEngine",
    "PairCostSchedule",
    "DEFAULT_PAIR_COSTS",
    "optimize_paths_constrained",
    "optimize_paths_joint_trmbid",
    "optimize_profile_paths_constrained",
    "optimize_profile_paths_joint_trmbid",
    "infer_roles",
    "edge_signature_records",
    "equation_signature_records",
    "variable_signature_records",
    "block_jacobian",
    "closure_residual_sensitivity",
    "schur_outer_sensitivity",
    "check_rr_equivalence",
    "check_bp_equivalence",
]
