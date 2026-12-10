"""Datos del enunciado (Proyecto 7, AeroSonde-I) y modelos físicos. Ningún método numérico."""
import numpy as np

# 1. Calibración del anemómetro:  A · c = W
A = np.array([[1.2, 0.3, 0.1], [0.2, 1.5, 0.4], [0.1, 0.2, 1.1]])      # V
W = np.array([15.5, -5.2, 3.1])                                         # m/s

# 2. Calibración barométrica:  ln P = m V + n
V = np.array([0.5, 1.2, 2.0, 2.8, 3.5, 4.1, 5.0])                       # V
LN_P = np.array([11.5, 10.8, 9.9, 9.1, 8.2, 7.5, 6.4])                  # ln(Pa)

# 3. Telemetría irregular -> malla regular
T_TEL = np.array([0, 12, 25, 43, 58, 71, 89, 105, 120, 145], float)                  # s
H_TEL = np.array([500, 650, 820, 1050, 1280, 1500, 1790, 2100, 2350, 2800], float)   # m
T_INICIO, T_FIN, N_PUNTOS = 0.0, 145.0, 200
T_REG = np.linspace(T_INICIO, T_FIN, N_PUNTOS)

# 4. Temperatura crítica:  T(t) = T_crítica
T_CRITICA, T_CRITICA_MIN, T_CRITICA_MAX = -10.0, -20.0, 0.0             # °C
temperatura = lambda t: 15 - 0.05 * t - 0.001 * t**2 + 2e-5 * t**3       # °C
dtemperatura = lambda t: -0.05 - 0.002 * t + 6e-5 * t**2                 # °C/s   (derivada exacta del modelo)
d2temperatura = lambda t: -0.002 + 1.2e-4 * t                            # °C/s²

# 6. Potencia del calefactor (W)
potencia = lambda t, vz: 5 + 0.1 * np.abs(vz) + 0.02 * np.asarray(t, float)
