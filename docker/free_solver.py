"""Send every CVXPY problem to the free solver Clarabel when there is no MOSEK licence.

The authors' code asks for MOSEK by name (orientation part), and CVXPY prefers
MOSEK when the package is installed. MOSEK needs a licence file. The problems
themselves are not changed. With a licence (MOSEKLM_LICENSE_FILE, or
~/mosek/mosek.lic) this module does nothing.
"""
import os

import cvxpy as cp

_SOLVE = cp.Problem.solve


def _solve_free(self, *args, **kwargs):
    if kwargs.get("solver") in (None, cp.MOSEK):
        kwargs["solver"] = cp.CLARABEL
    return _SOLVE(self, *args, **kwargs)


def has_licence():
    default = os.path.expanduser("~/mosek/mosek.lic")
    return bool(os.environ.get("MOSEKLM_LICENSE_FILE")) or os.path.exists(default)


def install():
    """Returns the name of the solver in use."""
    if has_licence():
        return "MOSEK"
    cp.Problem.solve = _solve_free
    return "CLARABEL"


SOLVER = install()
