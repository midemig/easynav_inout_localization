# tools

Herramientas de datos y análisis del proyecto INOUT (no son paquetes ROS: `COLCON_IGNORE`). Python
con `python3 -P` desde su carpeta; necesitan `requirements.txt` y, las que leen bags o lanzan nodos,
el workspace compilado y cargado (`source install/setup.bash`). Rutas de datos: `INOUT_DATA`
(por defecto `/naspool/bagfiles/in_out/hybrid_loc_ws`).

## i2nav_tools

- Preparación de datasets: `onedrive.py` / `gdrive.py` (descargas), `prepare_sequence.sh`
  (i2Nav → ROS 2, GT, mapas, config), `prepare_indoor_map.sh`, `prepare_fusionportable.py`,
  `ros1_to_ros2_subset.py`, `make_i2nav_config.py`, `make_ground_cloud.py`.
- `analysis/`:
  - GNSS: `gnss_transitions.py` (error por época, techo desde el mapa, entradas/salidas),
    `gnss_bias*.py`, `gnss_predict.py` (¿se puede predecir sesgo/covarianza?), `sat_visibility.py`.
  - Localizadores: `tch_data.py` (entradas de replay), `tch_online.py` (convierte runs online),
    `tch_eval.py`, `arb_transitions.py` (error y saltos en las transiciones; marca runs truncados),
    `tch_replay_all.sh` (replays offline), `arb_compare.py`, `arb_kidnap.py`, `arb_uwb*.py`.
  - Simulador: `gnss_env_grid.py` (rejilla de entorno GNSS del campus), `gnss_model_fit.py`
    (ajusta y valida el modelo GNSS de `inout_sim`), `sim_twin_data.py` (datos de evaluación de los
    gemelos).
  - Informes: `arb_assessment_report.py`, `sim_twin_report.py`, `*_report*.py`.

## urjc_gt

Ground truth de los bags URJC (se ejecutan dentro de `$INOUT_DATA/analysis`, con
`PYTHONPATH=<esta carpeta>` y ROS cargado):

1. `extract_basic.py`, `extract_scans.py <db3> <out> 0.1`, `extract_gnss.py` (u-blox: NAV-PVT, NMEA).
2. `lidar_odom.py <seq>`: odometría LiDAR (small_gicp).
3. two_floors: `relocalize_m03.py` contra el mapa M03 (`M03_geo.npy`, `F_M03_to_map.npy`).
   Secuencias GPS del 13-11: `posegraph_north.py gi1 gi2 gb1 gc1` (grafo de poses 4 → 6 GdL con
   lazos y anclajes a M03).
4. Mapas del campus: `make_indoor_map.py`, `make_campus_map.py` y luego
   `navmap_from_viewpoints` (paquete `easynav_hybrid_localizer`).
5. `add_odom_tf.py`: añade a un bag el TF odom → base_footprint que les falta a los del 13-11.
