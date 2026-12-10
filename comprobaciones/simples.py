"""Datos sencillos con solución hecha A MANO: cada my_ frente al resultado exacto y frente a la librería."""
import numpy as np
from matematicas import mis_funciones as my, libreria as lib
from ._tabla import registro
check = registro("Datos sencillos resueltos a mano")

# 1. Sistema 3×3: eliminación a mano → x = (1, 1, 2)
A, b = np.array([[2., 1, 1], [4, -6, 0], [-2, 7, 2]]), np.array([5., -2, 9])
check(1, "my_gauss 3×3", my.my_gauss(A, b), [1, 1, 2], "a mano: (1, 1, 2)", 1e-12)
check(1, "my_lu_resolver 3×3", my.my_lu_resolver(A, b), [1, 1, 2], "a mano: (1, 1, 2)", 1e-12)
P, L, U = my.my_lu(A); Pl, Ll, Ul = lib.lu(A)
check(1, "my_lu: P, L, U", np.r_[P, L, U], np.r_[Pl, Ll, Ul], "scipy.linalg.lu (PA = LU)", 1e-12)
D = np.array([[4., 1, 0], [1, 4, 1], [0, 1, 4]])                       # diagonal dominante
check(1, "my_jacobi", my.my_jacobi(D, D @ [1, 2, 3])[0], [1, 2, 3], "x = (1, 2, 3)", 1e-9)
check(1, "my_gauss_seidel", my.my_gauss_seidel(D, D @ [1, 2, 3])[0], [1, 2, 3], "x = (1, 2, 3)", 1e-9)
check(1, "my_numero_condicion", my.my_numero_condicion(A), lib.numero_condicion(A), "np.linalg.cond(A, inf)", 1e-9)

# 2. Recta por (0,1) (1,3) (2,4) (3,6): m = 32/20 = 1,6;  n = 1,1
x, y = np.array([0., 1, 2, 3]), np.array([1., 3, 4, 6])
check(2, "my_regresion recta", my.my_regresion(x, y), [1.6, 1.1], "a mano: y = 1,6x + 1,1", 1e-12)
check(2, "my_regresion parábola", my.my_regresion(x, y, 2), lib.regresion(x, y, 2), "np.polyfit grado 2", 1e-12)
check(2, "my_r2", my.my_r2(x, y, [1.6, 1.1]), 1 - 0.2 / 13, "a mano: 1 − 0,2/13", 1e-12)

# 3. Nodos (0,500) (10,700) (20,800): h(15) = 750;  fuera de rango repite el extremo
t, h = np.array([0., 10, 20]), np.array([500., 700, 800])
check(3, "my_interpolacion_lineal h(15)", my.my_interpolacion_lineal(t, h, [15]), [750], "a mano: 750 m", 1e-12)
check(3, "my_interpolacion_lineal fuera de rango", my.my_interpolacion_lineal(t, h, [-5, 30]),
      lib.interpolacion_lineal(t, h, [-5, 30]), "np.interp", 1e-12)
check(3, "my_lagrange = my_vandermonde", my.my_lagrange(t, h, [5, 15]), my.my_vandermonde(t, h, [5, 15]), "polinomio único", 1e-9)
check(3, "my_lagrange parábola", my.my_lagrange(t, h, [15]), [762.5], "a mano: P(15) = 762,5 m", 1e-9)

# 4. Integración de P(t) = 2t en [0, 4] (exacta 16) y de t³ (Simpson exacto hasta grado 3)
s = np.array([0., 2, 4])
check(4, "my_trapecio ∫2t", my.my_trapecio(2 * s, s), 16, "a mano: 16", 1e-12)
check(4, "my_simpson ∫t³", my.my_simpson(s**3, s), 64, "exacta: 4⁴/4 = 64", 1e-12)
check(4, "my_simpson vs scipy", my.my_simpson(s**3, s), lib.simpson(s**3, s), "scipy.integrate.simpson", 1e-12)

# 5. Derivada de t² con h = 0,5: las fórmulas de 3 puntos son exactas (f‴ = 0)
u = np.linspace(0, 2, 5)
check(5, "my_derivada de t²", my.my_derivada(u**2, u), 2 * u, "exacta: 2t", 1e-12)
check(5, "my_derivada vs np.gradient", my.my_derivada(np.sin(u), u), lib.derivada(np.sin(u), u), "np.gradient(edge_order=2)", 1e-12)

# 6. Ceros: √2 como raíz de x² − 2
f, df = lambda z: z**2 - 2, lambda z: 2 * z
check(6, "my_biseccion √2", my.my_biseccion(f, 1, 2)[0], np.sqrt(2), "√2", 1e-9)
check(6, "my_newton √2 (f′ exacta)", my.my_newton(f, 1, df)[0], np.sqrt(2), "√2", 1e-12)
check(6, "my_newton √2 (f′ numérica)", my.my_newton(f, 1)[0], np.sqrt(2), "√2", 1e-9)
check(6, "my_cero sin cambio de signo", my.my_cero(f, 2, 3) is None, True, "devuelve None", 0)
