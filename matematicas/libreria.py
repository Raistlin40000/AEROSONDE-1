"""Las mismas operaciones con NumPy / SciPy, con la misma interfaz y convenio que mis_funciones."""
import numpy as np
from scipy import linalg, integrate, optimize, interpolate

gauss = np.linalg.solve                                        # A x = b  (LAPACK gesv)
numero_condicion = lambda A: np.linalg.cond(A, np.inf)         # κ∞, mismo que my_numero_condicion
lu_resolver = lambda A, b: linalg.lu_solve(linalg.lu_factor(A), b)


def lu(A):
    """PA = LU, mismo convenio que my_lu (scipy devuelve A = P L U, por eso se traspone P)."""
    P, L, U = linalg.lu(A)
    return P.T, L, U


regresion = np.polyfit                                         # coeficientes descendentes
polyval = np.polyval
interpolacion_lineal = lambda x, y, xe: np.interp(xe, x, y)
interpolacion_polinomica = lambda x, y, xe: np.polyval(np.polyfit(x, y, len(x) - 1), xe)
lagrange = lambda x, y, xe: interpolate.lagrange(x, y)(xe)
trapecio = lambda y, x: np.trapezoid(y, x)                     # np.trapz en NumPy < 2
simpson = lambda y, x: integrate.simpson(y, x=x)
derivada = lambda y, x: np.gradient(y, x, edge_order=2)        # edge_order=2: O(h²) también en bordes
biseccion = lambda f, a, b, tol=1e-10: optimize.bisect(f, a, b, xtol=tol)
newton = lambda f, x0, df=None, tol=1e-12: optimize.newton(f, x0, fprime=df, tol=tol)
brent = optimize.brentq
raices_polinomio = np.roots
