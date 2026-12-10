# GRUPO 12 · AEROSONDE-1 · TEMA 7

- Pablo Rodríguez
- Teresa Peso
- Alejandro Roig

A continuación, quedan explicados tanto los requerimientos como la organización externa e interna del proyecto.

```
tema7/
├─ datos/            datos del enunciado y modelos físicos (sin métodos numéricos)
├─ matematicas/
│  ├─ mis_funciones.py   funciones my_ programadas desde cero (sin for ni while)
│  └─ libreria.py        las mismas operaciones con NumPy / SciPy, mismo convenio
├─ fisica/           los 6 apartados, cada uno en 1–2 líneas
├─ comprobaciones/   simples.py (datos a mano) · ordenes.py (orden de error) · reales.py (enunciado vs NumPy/SciPy/SymPy)
└─ graficas/         dashboard.py (interfaz) · figuras.py (PNG en graficas/salida) · dibujos.py
```

Ejecutar desde la carpeta `tema7` (o con el botón ▶ de VS Code sobre cada fichero):

```
pip install -r requirements.txt
python -m fisica                # resultados de los 6 apartados
python -m comprobaciones        # 52 comprobaciones
python -m graficas.dashboard    # interfaz interactiva
python -m graficas.figuras      # figuras PNG
```

Coherencia de órdenes: interpolación lineal, derivación (3 puntos) y trapecio son O(h²);
la cadena 3 → 5 → 6 mantiene orden 2 de principio a fin. Simpson (O(h⁴)) no es aplicable
porque la malla tiene 199 subintervalos.
