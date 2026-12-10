"""Una función de dibujo y un texto de panel por apartado. Los usan dashboard.py y figuras.py."""
import numpy as np
import datos as d
from matematicas import libreria as lib

AZUL, NARANJA, VERDE, GRIS, ROJO = "#2b6cb0", "#dd6b20", "#2f855a", "#4a5568", "#c53030"
dif = lambda a, b: float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def dibujar1(ax, r):
    ax.bar(["x", "y", "z"], r["c"], color=[AZUL, NARANJA, VERDE], width=0.5)
    list(map(lambda i, v: ax.annotate(f"{v:.4f}", (i, v), ha="center", va="bottom" if v > 0 else "top"), range(3), r["c"]))
    ax.axhline(0, color=GRIS, lw=0.8)
    ax.set(title="Sistema lineal A·c = W", xlabel="eje del anemómetro", ylabel="c [(m/s)/V]")


def dibujar2(ax, r):
    ax.plot(d.V, d.LN_P, "o", color=NARANJA, label="datos de calibración")
    ax.plot(d.V, r["m"] * d.V + r["n"], color=AZUL, label=f"ln P = {r['m']:.4f}·V + {r['n']:.4f}")
    ax.set(title=f"Mínimos cuadrados (R² = {r['r2']:.4f})", xlabel="voltaje V [V]", ylabel="ln P  (P en Pa)")
    ax.legend()


def dibujar3(ax, r):
    ax.plot(d.T_REG, r["h"], color=AZUL, lw=1.8, label="lineal a trozos (200 puntos)")
    ax.plot(d.T_REG, lib.lagrange(d.T_TEL, d.H_TEL, d.T_REG), "--", color=ROJO, lw=1.2, label="grado 9 (descartado: Runge)")
    ax.plot(d.T_TEL, d.H_TEL, "o", color=NARANJA, label="telemetría")
    ax.set(title="Interpolación de la trayectoria", xlabel="tiempo t [s]", ylabel="altitud h [m]")
    ax.legend(loc="upper left")


def dibujar4(ax, r):
    ax.plot(d.T_REG, d.temperatura(d.T_REG), color=AZUL, label="T(t)")
    ax.axhline(r["Tc"], color=ROJO, ls="--", label=f"T crítica = {r['Tc']:.1f} °C")
    ax.plot(r["t_min"], r["T_min"], "v", color=VERDE, ms=9, label=f"mínimo {r['T_min']:.2f} °C en {r['t_min']:.0f} s")
    if r["t_crit"] is not None:
        ax.plot(r["t_crit"], r["Tc"], "o", color=ROJO, ms=8, label=f"t_crit = {r['t_crit']:.3f} s")
    ax.set(title="T(t) = T crítica (bisección + Newton)", xlabel="tiempo t [s]", ylabel="T [°C]", ylim=(min(-22, r["Tc"] - 2), 50))
    ax.legend(loc="upper left")


def dibujar5(ax, r):
    ax.plot(d.T_REG, r["vz"], color=AZUL, label="v_z = dh/dt")
    ax.axhline(r["vz"].mean(), color=NARANJA, ls="--", label=f"media = {r['vz'].mean():.2f} m/s")
    ax.set(title="Diferencias finitas O(h²)", xlabel="tiempo t [s]", ylabel="v_z [m/s]")
    ax.legend()


def dibujar6(ax, r):
    ax.fill_between(d.T_REG, r["P"], color=AZUL, alpha=0.25, label=f"E = ∫P dt = {r['E']:.2f} J")
    ax.plot(d.T_REG, r["P"], color=AZUL, label="P = 5 + 0,1|v_z| + 0,02t")
    ax.set(title="Trapecio O(h²)", xlabel="tiempo t [s]", ylabel="P [W]", ylim=(0, r["P"].max() * 1.15))
    ax.legend(loc="lower right")


TEXTOS = {
    1: lambda r: (f"c = {np.round(r['c'], 4)} (m/s)/V\nκ∞(A) = {r['kappa']:.3f}: bien condicionado\n"
                  f"(1 % en voltajes → ≤ {r['kappa']:.1f} % en c)\nnp.linalg.solve: |Δ| = {dif(r['c'], lib.gauss(d.A, d.W)):.1e}"),
    2: lambda r: (f"m = {r['m']:.4f} 1/V\nn = {r['n']:.4f}\nR² = {r['r2']:.4f}\n"
                  f"P: {np.exp(r['m'] * 0.5 + r['n']) / 1e3:.1f} kPa → {np.exp(r['m'] * 5 + r['n']) / 1e3:.2f} kPa\n"
                  f"np.polyfit: |Δ| = {dif((r['m'], r['n']), lib.regresion(d.V, d.LN_P, 1)):.1e}"),
    3: lambda r: (f"200 puntos, Δt = {d.T_REG[1]:.4f} s\nh de {r['h'][0]:.0f} a {r['h'][-1]:.0f} m\n"
                  "Lineal a trozos: el grado 9 oscila\ny la sonda 'bajaría' (Runge)\n"
                  f"np.interp: |Δ| = {dif(r['h'], lib.interpolacion_lineal(d.T_TEL, d.H_TEL, d.T_REG)):.1e} m"),
    4: lambda r: ((f"t_crit = {r['t_crit']:.4f} s (bisección)" if r["t_crit"] is not None
                   else "SIN RAÍZ en [0, 145] s:\nno se cumple Bolzano")
                  + f"\nMínimo (Newton sobre T′ = 0):\n  t = {r['t_min']:.2f} s, T = {r['T_min']:.2f} °C"),
    5: lambda r: (f"v_z de {r['vz'].min():.2f} a {r['vz'].max():.2f} m/s\nmedia {r['vz'].mean():.2f} m/s ≈ {3.6 * r['vz'].mean():.0f} km/h\n"
                  f"np.gradient(edge_order=2): |Δ| = {dif(r['vz'], lib.derivada(np.interp(d.T_REG, d.T_TEL, d.H_TEL), d.T_REG)):.1e}"),
    6: lambda r: (f"E = {r['E']:.2f} J ({len(d.T_REG) - 1} subintervalos)\nPotencia media {r['E'] / d.T_FIN:.2f} W\n"
                  f"Simpson no aplicable: {len(d.T_REG) - 1} subint. (impar)\nnp.trapezoid: |Δ| = {dif(r['E'], lib.trapecio(r['P'], d.T_REG)):.1e} J"),
}
DIBUJAR = {1: dibujar1, 2: dibujar2, 3: dibujar3, 4: dibujar4, 5: dibujar5, 6: dibujar6}
TITULOS = {1: "1. Anemómetro", 2: "2. Barómetro", 3: "3. Trayectoria", 4: "4. Temperatura crítica",
           5: "5. Velocidad ascensional", 6: "6. Consumo energético"}
