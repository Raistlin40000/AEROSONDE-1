"""Guarda una figura PNG por apartado en graficas/salida/.  python -m graficas.figuras"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fisica import resolver_todo
from graficas.dibujos import DIBUJAR

SALIDA = pathlib.Path(__file__).resolve().parent / "salida"
SALIDA.mkdir(exist_ok=True)


def guardar(n, r):
    fig, ax = plt.subplots(figsize=(10, 5.6))
    DIBUJAR[n](ax, r); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(SALIDA / f"apartado{n}.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    list(map(lambda par: guardar(*par), resolver_todo().items()))
    print(f"6 figuras guardadas en {SALIDA}")
