# tools/ros_lab

Scripts de laboratorio para pruebas con ROS (OptiTrack/VRPN + Turtlebot + Tello).

Objetivo: tener herramientas pequenas, repetibles y con logging para:
- descubrir topicos relevantes (pose/camara),
- capturar referencias (rectangulo del volumen de trabajo),
- medir distancia (UGV <-> objeto) y latencias,
- grabar bags para reprocesar despues.

## Setup

En cada terminal:

```bash
source /opt/ros/noetic/setup.bash
source ~/ws_aerial_ground_perception/devel/setup.bash
```

## 1) Descubrir topicos de pose (OptiTrack / VRPN)

Con `roscore` y el nodo de VRPN ya corriendo:

```bash
python3 tools/ros_lab/list_pose_topics.py
python3 tools/ros_lab/list_pose_topics.py --filter vrpn
```

## 2) Capturar rectangulo de referencia (4 esquinas)

Coloca el Turtlebot en 4 posiciones (esquinas) y captura puntos:

```bash
python3 tools/ros_lab/capture_rectangle.py \
  --topic /vrpn_client_node/TURTLEBOT/pose \
  --out /tmp/tb_rect.json \
  --samples 30 \
  --margin 0.20
```

El archivo guarda:
- puntos capturados,
- min/max (rectangulo axis-aligned),
- una elipse (centro + semiejes) dentro del rectangulo,
- waypoints sugeridos para seguir la elipse.

## 3) Monitorear distancia (UGV <-> objeto) y guardar CSV

```bash
python3 tools/ros_lab/distance_monitor.py \
  --a /vrpn_client_node/TURTLEBOT/pose \
  --b /vrpn_client_node/OBJECT/pose \
  --rate 10 \
  --out /tmp/dist.csv
```

## Notas

- Estos scripts no asumen nombres fijos de topicos: se pasan por CLI.
- Para control/autonomia (trayectoria eliptica, geofence, etc.), agregaremos un controlador
  simple basado en OptiTrack cuando ya tengamos los topicos confirmados.

