# Estudio de arquitectura y propuesta del árbitro v2 (para retomar)

Última actualización: 2026-12-16. Estado: **v2 implementado (`easynav_arbiter_localizer`) y validado online en el banco simulado; pendiente la validación online con los bags reales y la decisión sobre las covarianzas (sección 7)**.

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

## 7. Implementación v2 (2026-12-16, aprobada por el usuario)

Paquete `easynav_arbiter_localizer`: `ArbiterCore` (sin ROS, 7 gtests), plugin `ArbiterLocalizer` (aloja AMCL; TF y
controlador de transición reutilizados del árbitro anterior), `config/arbiter.params.yaml`, `config/bench/`.
`arbiter_core_server` lo conecta al banco offline (método `core` de `evaluate.py`).

Cambios respecto al prototipo: la correlación es un tiempo por fuente (`correlation_time`, s), no un factor;
`min_quality` 0,4 por defecto.

Núcleo C++ en el banco offline (localizador de covarianza fija, mapa de interior): por defecto 0,48 sim / 0,96 real;
sin offset 0,33 / 0,81; con georreferencia 3,6 m mal 0,50 / 0,97; sin reset 0,81 / 2,62. Correlación del GNSS 30 s:
0,41 / 1,01.

**Online con el AMCL real**, 19 secuencias, mapa de interior, una ejecución por caso
(`tools/bench_eval/online/`; resultados en `~/inout_data/eval/online/res_online_indoor.txt`):

| árbitro | media | máx. | interior | exterior | transición | peor secuencia |
|---|---|---|---|---|---|---|
| nuevo (v2) | 0,59 | 5,02 | 0,07 | 0,75 | 0,33 | seq_083 1,90 |
| antiguo | 0,78 | 5,46 | 0,05 | 1,04 | 0,45 | seq_083 2,82 |

El nuevo gana en 11 de 19. Salvedades: una sola ejecución (el AMCL varía ±0,1 m de media entre ejecuciones); el
rumbo sale de la orientación de la IMU simulada, que es la verdadera, así que no hay deriva de giróscopo (favorece
sobre todo al antiguo, que no la estima).

Avisos:
- Los bags del banco no llevan perfiles de QoS: hay que reproducirlos con
  `--qos-profile-overrides-path config/bench/play_qos.yaml` o `/tf_static` no llega (lo hace `run_online.sh`). El
  arreglo de raíz está en `inout_sim/bench/postprocess.py`, sin tocar.
- No leer el `.db3` de una ejecución mientras graba (mata al grabador); `eval_online.py` solo lee las terminadas.
- Los mapas del banco (`maps/bench/`, fuera de git) salen de `online/prepare_bench_maps.py`.

Pendiente:
1. Decisión del usuario sobre las covarianzas: el v2 no usa el N-cornered hat; solo infla (regla 2) y no estima
   una covarianza que no venga en el mensaje. Propuesto: usar la varianza de incrementos cuando falte y publicar
   el cociente informado/observado; alternativa, el sombrero completo comparado en el banco.
2. Online con los bags reales: faltan los bags convertidos y los mapas del campus en el marco corregido.
3. Repetir el lote online con varias ejecuciones y con deriva de giróscopo; mapa completo; correlación 10 frente a 30 s.

## 8. Covarianzas y degradación de entradas (2026-12-17)

**Covarianzas** (decisión del usuario: versión sencilla). Una fuente sin covarianza (ceros, o un fix GNSS de tipo
desconocido) se pondera con la dispersión de sus incrementos frente a la odometría, tras 5 incrementos. Para todas
se publica `covariance_ratio` (desviación informada / observada; < 1 optimista, > 1 pesimista) en el estado y en
el diagnóstico. Solo es diagnóstico: el filtro nunca reduce una covarianza informada. 9 gtests.

**Degradación configurable, sin regenerar bags**: `tools/bench_eval/online/degrade_inputs.py`, un nodo entre el bag
y EasyNav (`run_online.sh` lo arranca con `DEGRADE="param:=valor ..."` y `SUFFIX=<etiqueta>`; el bag se reproduce
con `/tf` remapeado a `/tf_raw`):

| parámetro | efecto |
|---|---|
| `imu.gyro_bias_deg_min`, `imu.bias_walk_deg_min` | deriva del giróscopo (constante y paseo aleatorio), en la velocidad angular y en el yaw de la orientación |
| `odom.scale`, `odom.yaw_scale`, `odom.yaw_drift_deg_m`, `odom.noise_xy`, `odom.noise_yaw_deg` | odometría de ruedas peor, en el TF `odom -> base_footprint` y en el topic |
| `odom.covariance` (`keep`, `zero`, `scale` + `odom.covariance_scale`) | covarianzas del topic de odometría |
| `gnss.sigma_scale` | desviaciones del GNSS optimistas (< 1) o pesimistas (> 1) |
| `gnss.covariance: unknown` | GNSS sin covarianza |
| `seed` | semilla del ruido |

Ejemplo: `DEGRADE="imu.gyro_bias_deg_min:=-3.0 gnss.sigma_scale:=0.3" SUFFIX=g3opt ./run_online.sh new seq_011 indoor 91`
y `python eval_online.py new,new_g3opt indoor`. Offline, las mismas ideas como opciones de `evaluate.py`
(`--bias`, `odom_scale`, `gnss_sigma_scale`, `gnss_nocov`, `gnss_shift`).

Aviso: ni el árbitro nuevo ni el antiguo leen las covarianzas del topic de odometría (predicen con el TF y su propio
modelo de ruido), así que `odom.covariance` hoy no cambia nada en ellos.

Comprobado online en seq_011 (mapa de interior, una ejecución): sesgo inyectado −3 °/min → estimado −3,11;
cociente de covarianza del GNSS 0,89 / 2,93 / 8,78 con escala 0,3 / 1 / 3; sin covarianza se fusiona igual.
Errores: base 0,36 m; giróscopo −3 °/min 0,28; GNSS optimista 0,39; pesimista 0,23; sin covarianza 0,49;
odometría degradada (escala 0,95, giros ×1,2, ruido) 2,45 (1,84 en interior: AMCL usa el yaw de las ruedas del TF).

Primera ablación offline (núcleo C++, 19 secuencias, mapa de interior, −3 °/min): base 0,48; GNSS optimista 0,51;
pesimista 0,41; sin covarianza 0,51; giróscopo −6 °/min 0,53; **distancia de odometría −5 %: 1,12** (el v2 no
estima la escala de la odometría; el robot real tiene −2 a −4 %).

## 9. Online con los bags reales y AMCL (2026-12-17)

`tools/bench_eval/online/`: `prepare_real_bags.py` (bags sin cámaras y con el TF odom -> base_footprint en
`~/inout_data/eval/online/real_bags/`), `prepare_real_maps.py` (mapas en el marco corregido, 3D, cruzados: el de
cada secuencia sale de las otras; `maps/real/`, fuera de git), `run_real.sh <new|old> <seq> <full|indoor> <dominio>`,
`eval_real.py`. Configuración en `config/real/`. Resultados en `~/inout_data/eval/online/res_online_real.txt`.

Error medio (m), una ejecución por caso:

| | gi1 | gi2 | gb1 | media |
|---|---|---|---|---|
| nuevo, mapa de interior | 0,95 | 0,94 | 0,53 | 0,81 |
| antiguo, mapa de interior | 2,89 | 0,80 | 0,66 | 1,45 |
| nuevo, mapa completo | 0,21 | 0,16 | 0,18 | 0,18 |
| antiguo, mapa completo | 0,14 | 0,13 | 0,12 | 0,13 |

El antiguo no se re-ancla al volver a entrar en gi1 (4,44 m en interior). Con mapa completo es algo mejor que el
nuevo. Salvedades: GT reconstruido (trayectorias antiguas + old2new) y etiquetas in/out aproximadas; el NavMap sale
de las cuatro secuencias; el antiguo va sin el `urjc_heading_drift.params.yaml` perdido; `config/real` y `maps/real`
están enlazados a mano en `install/`; gc1 tiene mapas pero no bag ni ejecución; estampas del GNSS sin verificar.

## 10. Repeticiones, Orbit y alternativas sin parámetros (2026-12-17/18)

**Tres repeticiones** (nuevo con AMCL frente al antiguo; banco con −3 °/min de giróscopo):

| | nuevo | antiguo |
|---|---|---|
| banco, mapa de interior (19) | 0,62 | 1,02 |
| reales, mapa de interior (gi1 / gi2 / gb1) | 0,80 (0,71 / 1,05 / 0,64) | 1,16 (1,91 / 0,94 / 0,63) |
| reales, mapa completo | 0,14 | 0,13 |

Dispersión entre repeticiones: 0,02 m (mediana) el nuevo, 0,10 m el antiguo.

**Cambios del núcleo desde la sección 8**: escala de la odometría como estado (la enseñan las fuentes que no son GNSS);
`full_quality` (calidad de un ajuste perfecto, 0,8 para AMCL); veto al re-anclaje (`reanchor_veto`): una fuente de buena
calidad no re-ancla el filtro si otra fuente en uso descarta ese salto. 12 tests.

**OrbitLocalizer** (`EasyNavigation/easynav_plugins`, rama `orbit-localizer`), en `~/orbit_ws` sobre `~/inout_ws`:
- no compila contra el núcleo público: le faltan `PosePerception` y `TwistPerception` (solo para DVL y profundímetro);
  hay dos cabeceras de relleno en `~/orbit_ws/shim/` (compilar con `-DCMAKE_CXX_FLAGS=-I$HOME/orbit_ws/shim/include`);
- usa GPS como entrada (`gps.enabled`), en el mismo solver que los scans, con puerta chi-cuadrado (tras 10 rechazos
  seguidos acepta el siguiente); sin estado de offset;
- para alojarlo en el árbitro: `tools/bench_eval/online/orbit/orbit_hosting.patch` (publish_tf, `localizer.quality`,
  `localizer.reset_pose`) y `orbit/hosted.params.yaml` (su relocalización global y los gemelos de simetría apagados:
  encendidos, un Orbit perdido saltó 100 m a un sitio parecido y el árbitro se re-ancló ahí);
- `run_orbit.sh <seq> <full|indoor> <dominio>` (`HOSTED=1` para alojarlo), `summary_online.py`, `plot_online.py`.

Banco, mapa de interior (tabla por secuencia en `docs/resultados_orbit_banco_interior.md`, figuras en
`~/inout_data/eval/online/figs/`): árbitro + AMCL 0,62; árbitro + Orbit (solo mapa) 0,69; Orbit con su GPS 14,49;
antiguo 1,02. Orbit solo va bien cuando casi todo el recorrido está junto al edificio; con mapa completo dio 0,18 m en
la secuencia de prueba. Parámetros de Orbit: los que pasó el usuario, adaptados al LiDAR 3D y al Bonxai, sin afinar.

**Alternativas sin parámetros** (opciones de `Params`, apagadas por defecto; en el plugin, `alternatives.*`). Offline,
núcleo C++, localizador de covarianza fija, mapa de interior, sim (19, −3 °/min) / real (3):

| variante | sustituye | sim | real |
|---|---|---|---|
| base | | 0,45 | 0,55 |
| calidad como probabilidad (actualización tipo PDA; perdido / bueno = 0,5) | `unexplained_pull`, `min_quality`, `good_quality`, `full_quality` | 0,50 | 0,52 |
| suelo de la regla 2 desde el ruido de la odometría | `increments.floor` | 0,47 | 0,53 |
| offset sin prior informativo (σ 20 m) | `offset_sigma` | 0,46 | 0,55 |
| las tres juntas | 6 parámetros | 0,52 | 0,52 |
| correlación desde la autocorrelación de las innovaciones, (1 + r)/(1 − r) | `correlation_time` | 0,49 | 0,66 |
| las cuatro juntas | | 0,53 | 0,89 |
| intersección de covarianzas (solo la pose) | `correlation_time` | 1,63 | 0,96 |

Las cuatro juntas bajo degradación (sim / real): georreferencia 3,6 m mal 0,54 / 0,92; odometría −5 % 0,55 / 1,05; GNSS
optimista ×0,3 0,62 / 0,76 (base: 0,53 / 1,08); pesimista ×3 0,51 / 1,61 (base: 0,45 / 0,75). Con mapa completo:
0,15 / 0,11 (base 0,09 / 0,08).

Lectura: las tres primeras son neutras y quitan seis parámetros; la correlación desde las innovaciones protege frente a
un GNSS optimista pero empeora el caso nominal real y el pesimista; la intersección de covarianzas es demasiado
conservadora (el GNSS nunca se promedia; aplicada a todo el estado diverge). Pendiente: validar las tres neutras online
con AMCL (su calidad no pasa de 0,8 y el umbral 0,5 queda justo), y el sombrero de tres picos como regla 2 sin
parámetros. Estado del arte: `docs/ESTADO_DEL_ARTE.md`.
