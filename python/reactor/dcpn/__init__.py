"""LIA dynamically-coloured Petri-net specifications, bounded reactive modules, and their
EPR encoding for checking inductive invariants."""

from .specs import DCPN, ColorRecord, GuardedTransition, ImmediateTransition, Place, obj
from .lowering import DCPNReactiveModules, TokenModule, TransitionControllerModule
from .epr import Counterexample, EPRSystem, EPRVocabulary, FragmentError

__all__ = [
    "ColorRecord", "Counterexample", "DCPN", "DCPNReactiveModules", "EPRSystem",
    "EPRVocabulary", "FragmentError", "GuardedTransition", "ImmediateTransition", "Place",
    "TokenModule", "TransitionControllerModule", "obj",
]
