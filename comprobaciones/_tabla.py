"""Registro común: cada batería anota filas (grupo, qué, referencia, |dif|, ok) en su propia tabla."""
import numpy as np

TABLAS = {}


def registro(nombre):
    """Devuelve una función check(...) que anota sus filas en TABLAS[nombre]."""
    filas = TABLAS.setdefault(nombre, [])
    def check(grupo, que, valor, referencia, fuente, tol=1e-9):
        err = float(np.max(np.abs(np.asarray(valor, float) - np.asarray(referencia, float))))
        filas.append((grupo, que, fuente, err, err <= tol))
    return check


def imprimir(titulo, filas):
    print(f"\n{titulo}\n" + "-" * len(titulo))
    print("\n".join(map(lambda r: f"{r[0]:<4}{r[1]:<52}{r[2]:<34}{r[3]:>9.1e}  {'✔' if r[4] else '✘'}", filas)))
    print(f"→ {sum(map(lambda r: r[-1], filas))}/{len(filas)} superadas")
