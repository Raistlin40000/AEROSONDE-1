"""Resultados de fisica/ (datos del enunciado) frente a NumPy/SciPy y frente al cálculo EXACTO con SymPy."""
import numpy as np
import sympy as sp
from scipy import stats, optimize, integrate
import datos as d
from fisica import resolver_todo, apartado4
from matematicas import mis_funciones as my, libreria as lib
from ._tabla import registro
check = registro("Datos del enunciado frente a NumPy / SciPy / SymPy")

R = resolver_todo()
Q = lambda v: sp.Rational(str(v))                                   # decimal → fracción exacta
t = sp.symbols("t", real=True)

# 1. Anemómetro
A_ex, W_ex = sp.Matrix(d.A.tolist()).applyfunc(Q), sp.Matrix(d.W.tolist()).applyfunc(Q)
norma = lambda M: max(map(lambda fila: sum(map(abs, fila)), M.tolist()))
check(1, "c", R[1]["c"], lib.gauss(d.A, d.W), "np.linalg.solve", 1e-12)
check(1, "c", R[1]["c"], list(map(float, A_ex.LUsolve(W_ex))), "SymPy exacto", 1e-12)
check(1, "κ∞(A)", R[1]["kappa"], float(norma(A_ex) * norma(A_ex.inv())), "SymPy exacto", 1e-12)

# 2. Barómetro
lr = stats.linregress(d.V, d.LN_P)
Vs, Ls = list(map(Q, d.V)), list(map(Q, d.LN_P))
m_ex = (len(Vs) * sum(map(lambda v, l: v * l, Vs, Ls)) - sum(Vs) * sum(Ls)) / (len(Vs) * sum(map(lambda v: v**2, Vs)) - sum(Vs)**2)
check(2, "m, n", (R[2]["m"], R[2]["n"]), (lr.slope, lr.intercept), "scipy linregress", 1e-12)
check(2, "m, n", (R[2]["m"], R[2]["n"]), (float(m_ex), float((sum(Ls) - m_ex * sum(Vs)) / len(Vs))), "SymPy fórmula cerrada", 1e-12)
check(2, "R²", R[2]["r2"], lr.rvalue**2, "scipy linregress", 1e-12)

# 3. Trayectoria
h = R[3]["h"]
check(3, "h(t) en 200 puntos", h, lib.interpolacion_lineal(d.T_TEL, d.H_TEL, d.T_REG), "np.interp", 1e-9)
check(3, "pasa por los 10 nodos", my.my_interpolacion_lineal(d.T_TEL, d.H_TEL, d.T_TEL), d.H_TEL, "datos de telemetría", 1e-9)
check(3, "nº de descensos", np.sum(np.diff(h) < 0), 0, "la sonda no baja", 0)

# 4. Temperatura
T_ex = 15 - Q(0.05) * t - Q(0.001) * t**2 + Q(2e-5) * t**3
t_min_ex = max(sp.solve(sp.diff(T_ex, t), t))
check(4, "raíces de T = −10 °C en [0, 145] s", sum(map(lambda r: bool(0 <= r <= 145), sp.solve(T_ex + 10, t))), 0, "SymPy: solo t = −100 s", 0)
check(4, "t del mínimo", R[4]["t_min"], float(t_min_ex), "SymPy exacto (T′ = 0)", 1e-9)
check(4, "T mínima", R[4]["T_min"], float(T_ex.subs(t, t_min_ex)), "SymPy exacto", 1e-9)
check(4, "sin raíz en todo el Slider", sum(map(lambda tc: apartado4(tc)["t_crit"] is not None,
      np.linspace(d.T_CRITICA_MIN, d.T_CRITICA_MAX, 41))), 0, "Bolzano en [−20, 0] °C", 0)
check(4, "bisección con T_c = 20 °C", apartado4(20.0)["t_crit"], lib.brent(lambda s: d.temperatura(s) - 20, 50, 145), "scipy brentq", 1e-9)

# 5. Velocidad
vz = R[5]["vz"]
pend = np.diff(d.H_TEL) / np.diff(d.T_TEL)
lejos = np.all(np.abs(d.T_REG[:, None] - d.T_TEL) > 1.01 * (d.T_REG[1] - d.T_REG[0]), axis=1)
tramo = np.clip(np.searchsorted(d.T_TEL, d.T_REG, side="right") - 1, 0, len(pend) - 1)
check(5, "v_z", vz, lib.derivada(h, d.T_REG), "np.gradient(edge_order=2)", 1e-9)
check(5, "v_z lejos de los nodos", vz[lejos], pend[tramo][lejos], "pendiente exacta del tramo", 1e-9)
check(5, "∫ v_z dt", my.my_trapecio(vz, d.T_REG), d.H_TEL[-1] - d.H_TEL[0], "Δh = 2300 m", 1e-9)

# 6. Energía:  ∫(5 + 0,02 t) dt + 0,1·Δh   (ascenso monótono ⇒ ∫|v_z| dt = Δh)
E_ex = sp.integrate(5 + Q(0.02) * t, (t, 0, 145)) + Q(0.1) * 2300
P_tramos = lambda s: 5 + 0.1 * pend[np.clip(np.searchsorted(d.T_TEL, s, side="right") - 1, 0, 8)] + 0.02 * s
check(6, "E", R[6]["E"], lib.trapecio(R[6]["P"], d.T_REG), "np.trapezoid", 1e-9)
check(6, "E", R[6]["E"], float(E_ex), f"SymPy exacto ({E_ex} J)", 1e-9)
check(6, "E", R[6]["E"], sum(map(lambda a, b: integrate.quad(P_tramos, a, b)[0], d.T_TEL[:-1], d.T_TEL[1:])),
      "scipy quad por tramos", 1e-6)
