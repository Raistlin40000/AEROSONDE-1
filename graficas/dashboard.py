"""Dashboard de la misión (solo matplotlib.widgets).  python -m graficas.dashboard"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Button, Slider
import datos as d
from fisica import resolver_todo, apartado4
from graficas.dibujos import DIBUJAR, TEXTOS, TITULOS

R = resolver_todo()


def crear_interfaz():
    fig = plt.figure(figsize=(14, 8))
    fig.suptitle("AeroSonde-I · Análisis de telemetría", fontsize=15, fontweight="bold")
    ax, ax_txt = fig.add_axes([0.31, 0.20, 0.40, 0.68]), fig.add_axes([0.74, 0.20, 0.25, 0.68])
    ax_txt.axis("off")
    radio = RadioButtons(fig.add_axes([0.01, 0.40, 0.22, 0.48], title="Apartado"), list(TITULOS.values()))
    prev, sig = Button(fig.add_axes([0.01, 0.30, 0.105, 0.06]), "◀ Anterior"), Button(fig.add_axes([0.125, 0.30, 0.105, 0.06]), "Siguiente ▶")
    ax_sl = fig.add_axes([0.36, 0.07, 0.32, 0.03])
    slider = Slider(ax_sl, "T crítica [°C]", d.T_CRITICA_MIN, d.T_CRITICA_MAX, valinit=d.T_CRITICA, valstep=0.5)
    texto = ax_txt.text(0, 1, "", va="top", family="monospace", fontsize=9.5, bbox=dict(boxstyle="round", fc="#f7fafc", ec="#cbd5e0"))
    estado = {"n": 1}

    def mostrar(n):
        estado["n"], r = n, apartado4(slider.val) if n == 4 else R[n]      # el 4 depende del Slider
        ax.clear(); DIBUJAR[n](ax, r); ax.grid(alpha=0.3)
        texto.set_text(TEXTOS[n](r)); ax_sl.set_visible(n == 4); fig.canvas.draw_idle()

    radio.on_clicked(lambda et: mostrar(list(TITULOS.values()).index(et) + 1))
    prev.on_clicked(lambda _: radio.set_active((estado["n"] - 2) % 6))
    sig.on_clicked(lambda _: radio.set_active(estado["n"] % 6))
    slider.on_changed(lambda _: mostrar(4) if estado["n"] == 4 else None)
    mostrar(1)
    return fig, (radio, prev, sig, slider)              # se devuelven para que no los borre el recolector


if __name__ == "__main__":
    fig, widgets = crear_interfaz()
    plt.show()
