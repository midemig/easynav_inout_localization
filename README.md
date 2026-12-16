# easynav_inout_localization

Localización interior/exterior para [EasyNav](https://github.com/EasyNavigation/EasyNavigation)
(ROS 2 Rolling), del proyecto INOUT (URJC).

| Paquete / carpeta | Qué es |
|---|---|
| `easynav_arbiter_localizer` | **El método (v2).** Árbitro de fuentes de localización con un contrato mínimo (pose + covarianza, y opcionalmente calidad y reset) y un núcleo de tres reglas: `ArbiterCore` sin ROS, plugin `easynav_arbiter_localizer/ArbiterLocalizer`, tests. Diseño en su `README.md`; estudio y resultados en `docs/ESTADO_ARBITRO_V2.md`. |
| `easynav_source_arbiter` | **El método anterior (línea base).** Árbitro genérico de N fuentes de localización: evalúa, selecciona y fusiona las que se declaran en su configuración (un AMCL alojado, el GNSS, odometrías, UWB…), estima el sesgo de cada fuente sesgada contra un ancla y no salta en los relevos. Plugin `easynav_source_arbiter/SourceArbiter`, núcleo `ArbiterFilter` sin ROS, `arbiter_replay` offline y tests. Diseño en su `README.md`. |
| `easynav_hybrid_localizer` | Localizadores anteriores (`HybridLocalizer`, `TchLocalizer`), las configuraciones y mapas de los escenarios (URJC two_floors y campus, i2Nav, simulación), `run_experiment.sh`, `sensor_conditioner` y `navmap_from_viewpoints` (mapas NavMap/Bonxai desde nubes con viewpoints; `--export-obj`). |
| `patches/easynav_plugins_arbiter.patch` | Cambios en `easynav_plugins` que el árbitro necesita: AMCL con calidad, pistas, reinicio y consulta de encaje (`localizer.accepts_fit`), arreglo de la primera odometría; FusionLocalizer con `global_filter.plugin`. Ya están en el fork [`midemig/easynav_plugins`](https://github.com/midemig/easynav_plugins) (rama `inout`), que es el que importa `dependencies.repos`; el parche queda como referencia (`scripts/apply_patches.sh` lo aplica sobre un `easynav_plugins` de upstream). |
| `tools/` | Herramientas de datos y análisis (colcon las ignora): `bench_eval/` (banco offline y ejecuciones online sobre el banco simulado de `inout_sim`), `i2nav_tools/` (preparar i2Nav/FusionPortable, evaluación online/offline, análisis GNSS, ajuste del modelo GNSS del simulador, informes) y `urjc_gt/` (ground truth de los bags URJC: odometría LiDAR, relocalización contra el mapa, grafo de poses 6 GdL, mapas del campus). |

El gemelo simulado del campus URJC está en el repo hermano
[`inout_sim`](https://github.com/midemig/inout_sim).

## Instalación

Probado en Ubuntu 26.04 con ROS 2 Rolling (noviembre de 2026); con Ubuntu 24.04 + Rolling debería
servir igual. Hace falta ROS 2 Rolling instalado (`ros-rolling-desktop` o `ros-rolling-ros-base`)
y `python3-vcstool`, `python3-rosdep` y `python3-colcon-common-extensions`.

```bash
mkdir -p ~/inout_ws/src && cd ~/inout_ws/src
# repos privados: autenticarse antes (gh auth login, o clave SSH / token en GitHub)
git clone https://github.com/midemig/easynav_inout_localization.git
git clone https://github.com/midemig/inout_sim.git          # opcional: el simulador
vcs import < easynav_inout_localization/dependencies.repos  # EasyNavigation, NavMap, yaets y easynav_plugins (fork midemig)

cd ~/inout_ws
source /opt/ros/rolling/setup.bash   # en cada terminal nuevo (sin esto: "Could not find ament_cmake")
sudo rosdep init        # sólo la primera vez en el ordenador
rosdep update
rosdep install --from-paths src --ignore-src -r -y
# paquetes de Python sin clave de rosdep (odometría LiDAR ligera y herramientas de tools/);
# en Ubuntu 24.04+ pip necesita --user --break-system-packages, o un venv con --system-site-packages
pip install --user --break-system-packages -r src/easynav_inout_localization/requirements.txt

colcon build --symlink-install
source install/setup.bash
colcon test --packages-select easynav_source_arbiter && colcon test-result --verbose
```

`dependencies.repos` fija los commits con los que se desarrolló (EasyNav rolling de finales de
octubre de 2026). `easynav_plugins` viene del fork `midemig/easynav_plugins`, rama `inout` (upstream
`6228395` + nuestros cambios); para pasar a una versión más nueva de upstream hay que rebasar esa
rama.

## Uso

El árbitro se carga como localizador de EasyNav. Configuración de referencia (AMCL alojado como
ancla + GNSS del NavState como fuente sesgada):
`easynav_source_arbiter/config/arbiter.params.yaml`, cargada después de
`easynav_hybrid_localizer/config/amcl.params.yaml`.

Sobre los bags de los experimentos:

```bash
export INOUT_WS=~/inout_ws                      # el workspace colcon
export INOUT_DATA=/ruta/a/hybrid_loc_ws         # datos: bags convertidos, runs, evaluaciones ($H)
export INOUT_BAGS=/ruta/a/two_floors            # bags URJC two_floors originales (prueba_0x)
# una ejecución: modo arb (AMCL + GNSS), caso (p00_full, gi1_indoor, b01_full, campus_f9p, sgi1_indoor…)
src/easynav_inout_localization/easynav_source_arbiter/scripts/arbiter_online_job.sh arb gi1_indoor 101
# evaluación (error, saltos en las transiciones)
cd src/easynav_inout_localization/tools/i2nav_tools/analysis
python3 -P tch_online.py $INOUT_DATA/tch/data $INOUT_DATA/arbiter/online arb_gi1_indoor:gi1_full
python3 -P arb_transitions.py $INOUT_DATA/arbiter/online out.json arb_gi1_indoor
```

Los casos y lo que necesita cada uno están en la cabecera de `arbiter_online_job.sh`. Los bags y
los datos de evaluación no están en el repo: viven en el NAS del grupo
(`/naspool/bagfiles/in_out/hybrid_loc_ws` y `/naspool/bagfiles/two_floors`). Los mapas de todos los
escenarios sí (`easynav_hybrid_localizer/maps/`).

Offline, sin ROS: `ros2 run easynav_source_arbiter arbiter_replay <events.csv> <salida> [clave=valor …]`
sobre las entradas que escribe `tools/i2nav_tools/analysis/tch_data.py`.

## Variables de entorno

Los scripts usan `INOUT_WS`, `INOUT_DATA` e `INOUT_BAGS` (por defecto, las rutas del contenedor de
desarrollo: `/home/migueldm/C_Easynav`, `/naspool/bagfiles/in_out/hybrid_loc_ws`,
`/naspool/bagfiles/two_floors`). Las herramientas de Python se ejecutan con `python3 -P` desde su
carpeta.

## Licencia

Apache-2.0.
