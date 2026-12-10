"""Los 6 apartados del Proyecto 7. Cada uno llama a una función de matematicas/ con los datos de datos/."""
import datos as d
from matematicas import mis_funciones as my


def apartado1(A=d.A, W=d.W):                      # anemómetro: A·c = W
    return dict(c=my.my_gauss(A, W), kappa=my.my_numero_condicion(A))


def apartado2(V=d.V, lnP=d.LN_P):                 # barómetro: ln P = m V + n
    m, n = my.my_regresion(V, lnP, 1)
    return dict(m=m, n=n, r2=my.my_r2(V, lnP, (m, n)))


def apartado3(t=d.T_TEL, h=d.H_TEL):              # trayectoria en 200 puntos
    return dict(h=my.my_interpolacion_lineal(t, h, d.T_REG))


def apartado4(Tc=d.T_CRITICA):                    # T(t) = Tc  y mínimo térmico (T′ = 0)
    t_min = my.my_newton(d.dtemperatura, d.T_FIN, df=d.d2temperatura)[0]
    return dict(Tc=Tc, t_min=t_min, T_min=d.temperatura(t_min),
                t_crit=my.my_cero(lambda t: d.temperatura(t) - Tc, d.T_INICIO, d.T_FIN))


def apartado5(h):                                 # v_z = dh/dt, O(h²)
    return dict(vz=my.my_derivada(h, d.T_REG))


def apartado6(vz):                                # E = ∫ P dt, trapecio O(h²)
    P = d.potencia(d.T_REG, vz)
    return dict(P=P, E=my.my_trapecio(P, d.T_REG))


def resolver_todo(Tc=d.T_CRITICA):
    """Encadena los apartados: 3 → 5 → 6."""
    r3 = apartado3()
    r5 = apartado5(r3["h"])
    return {1: apartado1(), 2: apartado2(), 3: r3, 4: apartado4(Tc), 5: r5, 6: apartado6(r5["vz"])}
