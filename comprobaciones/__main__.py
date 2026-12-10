"""python -m comprobaciones  →  ejecuta las tres baterías y resume."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from comprobaciones import simples, ordenes, reales  # noqa: F401  (al importarse, anotan sus filas)
from comprobaciones._tabla import TABLAS, imprimir

list(map(lambda par: imprimir(*par), TABLAS.items()))
print(f"\nTOTAL: {sum(map(lambda f: sum(map(lambda r: r[-1], f)), TABLAS.values()))}/{sum(map(len, TABLAS.values()))} comprobaciones superadas")
