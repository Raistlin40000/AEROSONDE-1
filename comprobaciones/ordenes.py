"""Coherencia de los métodos: orden de error medido al dividir el paso entre 2.

p = log₂(error(h) / error(h/2)). Toda derivación e interpolación usada debe dar p ≈ 2,
el trapecio p ≈ 2 y Simpson p ≈ 4. Bisección: el intervalo se divide entre 2 (lineal).
Newton: los exponentes del error se duplican (cuadrática).
"""
import numpy as np
from matematicas import mis_funciones as my
from ._tabla import registro
check = registro("Orden de error de cada método (coherencia)")

f, df = np.sin, np.cos
orden = lambda error, h: np.log2(error(h) / error(h / 2))
malla = lambda h: np.arange(0, 2 + h / 2, h)                       # [0, 2] con paso h
H = 0.05
co = lambda nombre, p, esperado, fuente, tol: check("O", f"{nombre}  (p = {np.mean(p):.2f})", p, esperado, fuente, tol)

err_c = lambda h: abs(my.my_derivada_centrada(f(1 + np.r_[-h, 0, h]), 1 + np.r_[-h, 0, h])[0] - df(1))
err_a = lambda h: abs(my.my_derivada_adelantada(f(1 + np.r_[0, h, 2 * h]), 1 + np.r_[0, h, 2 * h])[0] - df(1))
err_r = lambda h: abs(my.my_derivada_retrasada(f(1 - np.r_[2 * h, h, 0]), 1 - np.r_[2 * h, h, 0])[0] - df(1))
err_d = lambda h: np.max(np.abs(my.my_derivada(f(malla(h)), malla(h)) - df(malla(h))))
err_f = lambda h: abs(my.my_derivada_f(f, 1.0, h) - df(1))
err_i = lambda h: np.max(np.abs(my.my_interpolacion_lineal(malla(h), f(malla(h)), malla(h / 4)) - f(malla(h / 4))))
err_t = lambda h: abs(my.my_trapecio(f(malla(h)), malla(h)) - (1 - np.cos(2)))
err_s = lambda h: abs(my.my_simpson(f(malla(h)), malla(h)) - (1 - np.cos(2)))

co("my_derivada_centrada", orden(err_c, H), 2, "orden 2", 0.1)
co("my_derivada_adelantada", orden(err_a, H), 2, "orden 2", 0.1)
co("my_derivada_retrasada", orden(err_r, H), 2, "orden 2", 0.1)
co("my_derivada (toda la malla)", orden(err_d, H), 2, "orden 2", 0.1)
co("my_derivada_f (la usa my_newton)", orden(err_f, 0.01), 2, "orden 2", 0.1)
co("my_interpolacion_lineal", orden(err_i, 0.1), 2, "orden 2", 0.1)
co("my_trapecio", orden(err_t, 0.1), 2, "orden 2", 0.1)
co("my_simpson", orden(err_s, 0.1), 4, "orden 4", 0.1)

semi = np.array(my.my_biseccion(lambda z: z**2 - 2, 1, 2)[2])
co("my_biseccion: razón entre semianchuras", semi[1:] / semi[:-1], 0.5, "lineal, razón 1/2", 1e-12)
pasos = np.log10(my.my_newton(lambda z: z**2 - 2, 1, lambda z: 2 * z)[2][1:5])
co("my_newton: log e(k+1) / log e(k)", pasos[3] / pasos[2], 2, "cuadrática", 0.3)
