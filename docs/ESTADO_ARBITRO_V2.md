# Estudio de arquitectura y propuesta del árbitro v2 (para retomar)

Última actualización: 2026-12-16. Estado: **veredicto dado al usuario; pendiente de su visto bueno para implementar**.

## 1. Qué se pidió

Retomar el sistema de cambio entre fuentes de localización con el criterio «útil, sencillo, elegante y
publicable»: evaluar el algoritmo actual (`easynav_source_arbiter`), proponer mejoras y decidir entre un sistema
con localizadores como plugins y uno que lo integre todo.

## 2. Banco offline (`tools/bench_eval/`)

Todo corre sin ROS con `~/gnss_sim_ws/.venv/bin/python`, datos en `~/inout_data/eval/`.

| fichero | qué hace |
|---|---|
| `extract.py` | secuencia del banco (o bag real con `--real`) → npz: odometría, IMU, GNSS en el marco del mapa, GT, etiquetas, scans a 5 Hz |
| `build_maps.py` | mapas 2D (rejilla 0,1 m, banda de altura 0,4–2,2 m) desde el GT: `map_full`, `map_indoor` (scans tomados bajo techo) |
| `prepare_real.py` | bags reales gi1/gi2/gb1/gc1 al formato del banco (GT = `urjc_*_trajectory.txt` + old2new) y mapas cruzados (el mapa de cada secuencia sale de las otras) |
| `core.py` | registro scan-mapa sobre campo de distancias, EKF, localizador de mapa «caja negra» (`MapLocalizer`) |
| `methods.py` | esquemas: `map`, `gnss`, `tight` (un filtro con el registro dentro), `loose` (árbitro de localizadores), `arbiter` (el `ArbiterFilter` C++ actual en lazo cerrado, vía `arbiter_server.cpp`) |
| `evaluate.py` | `python evaluate.py <tag>=<método>[,k=v…] --map indoor|full|real-indoor|real-full --bias -3 [--seqs …] [--per-seq]` |
| `plot_run.py`, `characterize.py`, `dbg_arb.py` | diagnóstico |

`arbiter_server` se compila con:
`g++ -O2 -std=c++17 -I ../../easynav_source_arbiter/include -I /usr/include/eigen3 ../../easynav_source_arbiter/src/easynav_source_arbiter/ArbiterFilter.cpp arbiter_server.cpp -o arbiter_server`

Condiciones: 19 secuencias del piloto (falta seq_074), sesgo de giróscopo inyectado de −3 °/min (el simulado es
casi perfecto; el real deriva −2 a −4,5 °/min), pose inicial conocida, una sola semilla.

## 3. Resultados (error horizontal medio, m)

Mapa solo de interior (el caso que obliga a cambiar de fuente):

| esquema | sim (19) | real (gi1, gi2, gb1) |
|---|---|---|
| solo localizador de mapa | 2,16 | 3,95 |
| solo GNSS + odometría | 3,54 | 1,89 |
| árbitro actual (C++, lazo cerrado con mi localizador) | 0,85 (máx. 22) | 2,9 |
| integrado (`tight`) | 0,34 | 0,60 |
| plugins: covarianza honesta + calidad + reset | 0,33 | 0,60 |
| plugins: covarianza fija + calidad + reset | 0,37 | 0,65 |
| plugins sin reset | 0,55 (máx. 22) | 2,28 |
| plugins sin calidad (covarianza fija) | 2,18 | 3,28 |

Con mapa completo todos quedan entre 0,04 y 0,10 m (sim) y 0,12–0,23 m (real).

Modelo de la fuente sesgada (GNSS), filtro integrado, mapa de interior:

| modelo | sim | real | sim con georreferencia 3,6 m mal | real ídem |
|---|---|---|---|---|
| sin offset | 0,34 | 0,60 | 1,86 | 3,78 |
| offset constante (σ 2 m) + correlación 30 + inflado por incrementos | 0,54 | 0,86 | 0,54 | 0,86 |
| offset Gauss-Markov (σ 2 m, τ 120 s) | 0,56 | 1,08 | 0,59 | 0,81 |

## 4. Salvedades

- El árbitro actual **no** se ha ejecutado online con AMCL sobre el banco nuevo. Sus cifras salen de mi arnés, con
  otro localizador de mapa y sin `hints`/`fits`; con AMCL daba 0,4–0,7 m en sesiones anteriores. Fallos vistos en
  las trazas (`dbg_arb.py`): no estima el sesgo del giróscopo (el sesgo del GNSS absorbe la deriva) y, al volver a
  entrar, reinicia una y otra vez un ancla ya convergida y no se re-ancla.
- Prototipos en Python y en 2D. gc1 (cañón, pendientes) queda fuera: falla hasta con mapa completo (2,4 m).
- El localizador «caja negra» es un scan-matcher mío; la variante de covarianza fija imita a un filtro de partículas.
- Etiquetas in/out de los bags reales aproximadas (posiciones del gemelo simulado).
- Sin pruebas de secuestro ni de arranque con pose desconocida.

## 5. Veredicto y diseño propuesto

Arquitectura de **plugins**, con un núcleo nuevo y un contrato mínimo. Con calidad y reset iguala al filtro
integrado; sin alguno de los dos falla. Integrarlo todo no aporta precisión y pierde la generalidad.

Contrato de una fuente: pose + covarianza; opcional `quality` ∈ [0, 1] (parte de sus datos que explica su
modelo); opcional `reset(pose, cov)`. Ya existen como claves del NavState en el fork de `easynav_plugins`.

Núcleo (un EKF: pose, sesgo del giróscopo, un offset constante por fuente sesgada) con tres reglas:
1. **Covarianza acotada por la calidad**: lo que el mapa no explica puede desplazar la estima (`reg_cov`).
2. **La odometría como patrón de transferencia**: lo que una fuente se mueve respecto a la odometría entre dos
   medidas infla su ruido; sus errores se tratan como correlados (factor de correlación).
3. **Gana quien tiene evidencia**: un localizador con calidad alta que discrepa de forma sostenida re-ancla el
   filtro; uno perdido (calidad baja) se re-siembra con la estima fusionada.

Fuera: N-cornered hat, máquina de exclusión/readmisión, secuestro, consultas de encaje (anillo, rejilla), sesgo en
dos componentes. De 79 parámetros a unos 15.

## 6. Siguientes pasos (si el usuario aprueba)

1. Núcleo C++ sin ROS + gtests, portado de `core.py`/`methods.py` (`loose`).
2. Plugin EasyNav (aloja AMCL como ahora; mismas claves del NavState).
3. Validación online con AMCL real: banco (mapas Bonxai/NavMap del mundo escaneado por generar) y bags reales.
4. Ablaciones y líneas base para el artículo; las 80 secuencias restantes; secuestro y arranque en frío.
