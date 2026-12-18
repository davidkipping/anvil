"""anvil: MCMC sampling engine optimized for Apple Silicon via MLX.

Thousands of parallel chains on the GPU in well-conditioned float32;
float64 offset handling and diagnostics on the CPU; one shared engine
under gradient-based (ChEES-HMC) and gradient-free (ensemble) kernels.
"""

from . import diagnostics
from .diagnostics import (Diagnostics, WarmupReport, diagnose,
                          warmup_report, whitened_shape)
from .emcee_api import EnsembleSampler, HMCSampler
from . import evidence
from .evidence import (EvidenceCheck, EvidenceResult, SMCResult, TemperedLogDensity,
                       bridge_evidence, check_flow_evidence, flow_evidence,
                       laplace_evidence, smc)
from . import flow
from .engine import Results, ResumeState, SavedResults, load_results, load_state, run
from . import metadata
from .kernels import ChEESHMC, DEMove, EnsembleKernel, StretchMove
from .logdensity import FunctionLogDensity, LogDensity
from .optimize import OptimizeResult, optimize
from . import priors
from .priors import (Gaussian, ImproperFlat, LogUniform, Prior,
                     TruncatedGaussian, Uniform)
from .precision import (Certificate, PrecisionPolicy, certify,
                        validate_precision)
from .transforms import (JointLogDensity, ParamSpec, Transform,
                         TransformedLogDensity, joint)

__version__ = "0.16.0"

__all__ = [
    "ChEESHMC",
    "DEMove",
    "EnsembleKernel",
    "EnsembleSampler",
    "EvidenceResult",
    "HMCSampler",
    "JointLogDensity",
    "FunctionLogDensity",
    "LogDensity",
    "OptimizeResult",
    "ParamSpec",
    "Prior",
    "Uniform",
    "LogUniform",
    "Gaussian",
    "TruncatedGaussian",
    "ImproperFlat",
    "priors",
    "Certificate",
    "Diagnostics",
    "EvidenceCheck",
    "PrecisionPolicy",
    "Results",
    "ResumeState",
    "SMCResult",
    "SavedResults",
    "StretchMove",
    "TemperedLogDensity",
    "Transform",
    "WarmupReport",
    "TransformedLogDensity",
    "bridge_evidence",
    "check_flow_evidence",
    "diagnose",
    "diagnostics",
    "evidence",
    "flow",
    "flow_evidence",
    "joint",
    "laplace_evidence",
    "load_results",
    "load_state",
    "metadata",
    "optimize",
    "certify",
    "run",
    "smc",
    "validate_precision",
    "warmup_report",
    "whitened_shape",
]
