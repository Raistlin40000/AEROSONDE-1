"""Métodos numéricos programados desde cero (my_).

Solo NumPy para manejar arrays; ningún método numérico de librería.
Sin for/while: pasos fijos con reduce, procesos hasta converger con recursión.
Orden de error: derivación e interpolación O(h²), trapecio O(h²), Simpson O(h⁴).
"""
from functools import reduce
import numpy as np


def _intercambio(n, k, p):
    """Índices 0..n-1 con las filas k y p intercambiadas."""
    i = np.arange(n); i[[k, p]] = p, k
    return i


# ── 1. Sistemas lineales ───────────────────────────────────────────────────────
def my_sustitucion_regresiva(U, c):
    """U x = c con U triangular superior, de la última fila a la primera."""
    paso = lambda x, i: np.r_[x[:i], (c[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i], x[i + 1:]]
    return reduce(paso, range(len(c) - 1, -1, -1), np.zeros(len(c)))


def my_sustitucion_progresiva(L, c):
    """L y = c con L triangular inferior, de la primera fila a la última."""
    paso = lambda y, i: np.r_[y[:i], (c[i] - L[i, :i] @ y[:i]) / L[i, i], y[i + 1:]]
    return reduce(paso, range(len(c)), np.zeros(len(c)))


def my_gauss(A, b, tol=1e-14):
    """A x = b por eliminación gaussiana con pivoteo parcial. ValueError si A es singular."""
    def paso(M, k):
        M = M[_intercambio(len(M), k, k + np.argmax(np.abs(M[k:, k])))]
        if abs(M[k, k]) < tol:
            raise ValueError(f"Matriz singular: pivote nulo en la columna {k}")
        return np.vstack([M[:k + 1], M[k + 1:] - np.outer(M[k + 1:, k] / M[k, k], M[k])])
    U = reduce(paso, range(len(b)), np.column_stack([A, b]).astype(float))
    return my_sustitucion_regresiva(U[:, :-1], U[:, -1])


def my_lu(A, tol=1e-14):
    """PA = LU (Doolittle con pivoteo parcial). Devuelve P, L, U."""
    def paso(PLU, k):
        P, L, U = map(np.copy, PLU)
        s = _intercambio(len(U), k, k + np.argmax(np.abs(U[k:, k])))
        P, U, L[:, :k] = P[s], U[s], L[s, :k]          # los multiplicadores viajan con su fila
        if abs(U[k, k]) < tol:
            raise ValueError(f"Matriz singular en la columna {k}")
        L[k + 1:, k] = U[k + 1:, k] / U[k, k]
        return P, L, U - np.outer(np.r_[np.zeros(k + 1), L[k + 1:, k]], U[k])
    n = len(A)
    return reduce(paso, range(n), (np.eye(n), np.eye(n), np.asarray(A, float)))


def my_lu_resolver(A, b):
    """A x = b con PA = LU:  L y = P b,  U x = y."""
    P, L, U = my_lu(A)
    return my_sustitucion_regresiva(U, my_sustitucion_progresiva(L, P @ np.asarray(b, float)))


def my_dominancia_diagonal(A):
    """True si A es estrictamente diagonal dominante por filas (Jacobi y G-S convergen)."""
    A = np.abs(np.asarray(A, float))
    return bool(np.all(2 * np.diag(A) > A.sum(axis=1)))


def _iterar(paso, x, tol, maxit, k=0, hist=()):
    """x_{k+1} = paso(x_k) hasta ||x_{k+1} - x_k||∞ < tol o maxit. Devuelve (x, iteraciones, historial)."""
    x_new = paso(x)
    hist = hist + (np.max(np.abs(x_new - x)),)
    return (x_new, k + 1, list(hist)) if hist[-1] < tol or k + 1 >= maxit \
        else _iterar(paso, x_new, tol, maxit, k + 1, hist)


def my_jacobi(A, b, x0=None, tol=1e-10, maxit=500):
    """Jacobi: x⁽ᵏ⁺¹⁾ = D⁻¹ (b − (L+U) x⁽ᵏ⁾), todas las componentes a la vez."""
    A, b = np.asarray(A, float), np.asarray(b, float)
    D = np.diag(A)
    return _iterar(lambda x: (b - (A - np.diag(D)) @ x) / D, np.zeros_like(b) if x0 is None else x0, tol, maxit)


def my_gauss_seidel(A, b, x0=None, tol=1e-10, maxit=500):
    """Gauss-Seidel: como Jacobi, pero cada xᵢ nueva se usa en cuanto se calcula."""
    A, b = np.asarray(A, float), np.asarray(b, float)
    comp = lambda x, i: np.r_[x[:i], (b[i] - A[i, :i] @ x[:i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i], x[i + 1:]]
    return _iterar(lambda x: reduce(comp, range(len(b)), x), np.zeros_like(b) if x0 is None else x0, tol, maxit)


def my_norma_inf(A):
    """||A||∞: máxima suma de |aᵢⱼ| por filas."""
    return float(np.max(np.sum(np.abs(np.asarray(A, float)), axis=1)))


def my_inversa(A):
    """A⁻¹ columna a columna resolviendo A x = eⱼ con my_gauss."""
    return np.column_stack(list(map(lambda e: my_gauss(A, e), np.eye(len(A)))))


def my_numero_condicion(A):
    """κ∞(A) = ||A||∞ · ||A⁻¹||∞."""
    return my_norma_inf(A) * my_norma_inf(my_inversa(A))


# ── 2. Regresión ───────────────────────────────────────────────────────────────
def my_polyval(c, x):
    """Polinomio de coeficientes descendentes evaluado con Horner."""
    return reduce(lambda acc, ci: acc * np.asarray(x, float) + ci, c, np.zeros_like(np.asarray(x, float)))


def my_regresion(x, y, grado=1):
    """Mínimos cuadrados: (VᵀV) a = Vᵀ y con my_gauss. Coeficientes descendentes (como np.polyfit)."""
    if len(x) <= grado:
        raise ValueError("Hacen falta al menos grado+1 puntos")
    V = np.asarray(x, float)[:, None] ** np.arange(grado, -1, -1)
    return my_gauss(V.T @ V, V.T @ np.asarray(y, float))


def my_r2(x, y, c):
    """Coeficiente de determinación R² = 1 − SS_res / SS_tot."""
    y = np.asarray(y, float)
    return 1 - np.sum((y - my_polyval(c, x)) ** 2) / np.sum((y - y.mean()) ** 2)


# ── 3. Interpolación ───────────────────────────────────────────────────────────
def _nodos_distintos(x):
    if len(np.unique(x)) != len(x):
        raise ValueError("Los nodos x deben ser distintos")


def my_interpolacion_lineal(x, y, xe):
    """Lineal a trozos, error O(h²). Fuera de [x₀, xₙ] repite el extremo (igual que np.interp)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    _nodos_distintos(x)
    xe = np.clip(np.asarray(xe, float), x[0], x[-1])
    i = np.clip(np.searchsorted(x, xe, side="right") - 1, 0, len(x) - 2)
    return y[i] + (y[i + 1] - y[i]) * (xe - x[i]) / (x[i + 1] - x[i])


def my_vandermonde(x, y, xe):
    """Polinomio interpolador: V a = y (Vᵢⱼ = xᵢ^(n−j)) con my_gauss, evaluado con Horner."""
    _nodos_distintos(x)
    return my_polyval(my_gauss(np.asarray(x, float)[:, None] ** np.arange(len(x) - 1, -1, -1), y), xe)


def my_lagrange(x, y, xe):
    """P(t) = Σ yᵢ Lᵢ(t),  Lᵢ(t) = Π_{j≠i} (t − xⱼ)/(xᵢ − xⱼ). Vectorizado."""
    x, xe = np.asarray(x, float), np.atleast_1d(np.asarray(xe, float))
    _nodos_distintos(x)
    otros = ~np.eye(len(x), dtype=bool)
    num = np.prod(np.where(otros, xe[:, None, None] - x, 1.0), axis=2)
    return num / np.prod(np.where(otros, x[:, None] - x, 1.0), axis=1) @ np.asarray(y, float)


# ── 4. Integración ─────────────────────────────────────────────────────────────
def my_trapecio(y, x):
    """Trapecio compuesto, error O(h²). Admite paso no uniforme."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2))


def my_simpson(y, x):
    """Simpson 1/3 compuesto, error O(h⁴). Exige paso uniforme y nº PAR de subintervalos."""
    y = np.asarray(y, float)
    if len(y) < 3 or (len(y) - 1) % 2:
        raise ValueError(f"Simpson 1/3 necesita un número PAR de subintervalos (hay {len(y) - 1})")
    return float(_paso(x) / 3 * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum() + y[-1]))


# ── 5. Derivación (todas de 3 puntos, error O(h²)) ─────────────────────────────
def _paso(x, tol=1e-9):
    """Paso h de una malla; ValueError si no es uniforme."""
    h = np.diff(np.asarray(x, float))
    if np.max(np.abs(h - h[0])) > tol * max(1.0, abs(h[0])):
        raise ValueError("Este método requiere paso uniforme")
    return h[0]


def my_derivada_centrada(y, x):
    """f′(xᵢ) ≈ (yᵢ₊₁ − yᵢ₋₁)/2h,  error −h²f‴/6.  Puntos 1..n−2."""
    y = np.asarray(y, float)
    return (y[2:] - y[:-2]) / (2 * _paso(x))


def my_derivada_adelantada(y, x):
    """f′(xᵢ) ≈ (−3yᵢ + 4yᵢ₊₁ − yᵢ₊₂)/2h,  error h²f‴/3.  Puntos 0..n−3."""
    y = np.asarray(y, float)
    return (-3 * y[:-2] + 4 * y[1:-1] - y[2:]) / (2 * _paso(x))


def my_derivada_retrasada(y, x):
    """f′(xᵢ) ≈ (3yᵢ − 4yᵢ₋₁ + yᵢ₋₂)/2h,  error h²f‴/3.  Puntos 2..n−1."""
    y = np.asarray(y, float)
    return (3 * y[2:] - 4 * y[1:-1] + y[:-2]) / (2 * _paso(x))


def my_derivada(y, x):
    """Derivada en todos los puntos, O(h²): adelantada en x₀, centrada dentro, retrasada en xₙ."""
    return np.r_[my_derivada_adelantada(y[:3], x[:3]), my_derivada_centrada(y, x), my_derivada_retrasada(y[-3:], x[-3:])]


def my_derivada_f(f, x, h=1e-6):
    """Derivada centrada O(h²) de una FUNCIÓN f en x (la usa my_newton sin f′ exacta)."""
    return (f(x + h) - f(x - h)) / (2 * h)


# ── 6. Ceros de funciones ──────────────────────────────────────────────────────
def my_hay_cambio_de_signo(f, a, b):
    """Teorema de Bolzano: True si f(a)·f(b) ≤ 0."""
    return bool(f(a) * f(b) <= 0)


def my_biseccion(f, a, b, tol=1e-10, maxit=200):
    """Bisección recursiva. Devuelve (raíz, iteraciones, semianchuras). ValueError sin cambio de signo."""
    if not my_hay_cambio_de_signo(f, a, b):
        raise ValueError("Bolzano no se cumple: f(a) y f(b) tienen el mismo signo")
    def iterar(a, fa, b, k, hist):
        c, fc = a + (b - a) / 2, f(a + (b - a) / 2)
        hist = hist + [(b - a) / 2]
        if fc == 0 or fa == 0 or hist[-1] < tol or k + 1 >= maxit:
            return (a if fa == 0 else c), k + 1, hist
        return iterar(a, fa, c, k + 1, hist) if fa * fc < 0 else iterar(c, fc, b, k + 1, hist)
    return iterar(a, f(a), b, 0, [])


def my_cero(f, a, b):
    """Raíz por bisección si hay cambio de signo en [a, b]; None si no lo hay."""
    return my_biseccion(f, a, b)[0] if my_hay_cambio_de_signo(f, a, b) else None


def my_newton(f, x0, df=None, tol=1e-12, maxit=100):
    """Newton-Raphson recursivo. Sin df usa my_derivada_f (O(h²)). Devuelve (raíz, iteraciones, pasos)."""
    df = df or (lambda t: my_derivada_f(f, t))
    def iterar(x, k, hist):
        if df(x) == 0:
            raise ZeroDivisionError(f"f′(x) = 0 en x = {x}")
        x_new = x - f(x) / df(x)
        hist = hist + [abs(x_new - x)]
        return (x_new, k + 1, hist) if hist[-1] < tol or k + 1 >= maxit else iterar(x_new, k + 1, hist)
    return iterar(float(x0), 0, [])
