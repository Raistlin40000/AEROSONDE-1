"""python -m fisica  →  imprime los resultados de los 6 apartados."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fisica import resolver_todo

R = resolver_todo()
print(f"""1 · c = {R[1]['c'].round(4)} (m/s)/V   κ∞ = {R[1]['kappa']:.3f}
2 · ln P = {R[2]['m']:.4f}·V + {R[2]['n']:.4f}   R² = {R[2]['r2']:.4f}
3 · h(t) en {len(R[3]['h'])} puntos: {R[3]['h'][0]:.0f} → {R[3]['h'][-1]:.0f} m
4 · t_crit = {R[4]['t_crit']}  (sin raíz si None)   mínimo T = {R[4]['T_min']:.2f} °C en t = {R[4]['t_min']:.2f} s
5 · v_z de {R[5]['vz'].min():.2f} a {R[5]['vz'].max():.2f} m/s, media {R[5]['vz'].mean():.2f} m/s
6 · E = {R[6]['E']:.2f} J""")
