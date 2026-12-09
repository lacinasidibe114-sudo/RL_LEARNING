# robot_deploy_ros2 — Déploiement de la politique Isaac Lab (Go2) avec ROS 2 Humble + Gazebo

Workspace colcon qui teste dans Gazebo (Ignition **Fortress**) la politique de locomotion entraînée avec
RSL-RL dans `../my_robot` (tâche `Template-My-Robot-Flat-v0`, suivi de vitesse `vx, vy, wz`).

```
RL_LEARNING/
├── my_robot/                  projet Isaac Lab (entraînement)  ← ne JAMAIS lancer colcon ici
└── robot_deploy_ros2/         workspace ROS 2 (ce dossier)
    └── src/
        ├── go2_description/   URDF + meshes du Go2 (porté de ROS 1 / catkin vers ROS 2 / ament)
        └── go2_rl_deploy/     déploiement : nœud de politique, ros2_control, Gazebo, tests
            ├── go2_rl_deploy/policy_node.py     obs -> MLP -> cibles articulaires
            ├── go2_rl_deploy/tracking_test.py   test automatique du suivi de vitesse
            ├── scripts/export_policy.py         checkpoint .pt -> policy.npz + policy_meta.json
            ├── scripts/extract_isaac_inertia.py masses/inerties simulées par Isaac -> config/isaac_inertial.yaml
            ├── policy/                          politique exportée (dernier checkpoint)
            ├── config/                          ros2_control (PD), paramètres du nœud, inerties Isaac
            ├── urdf/go2_rl_gazebo.urdf.xacro    URDF + ros2_control + IMU + odométrie
            ├── worlds/flat.sdf                  sol plat
            └── launch/go2_rl_gazebo.launch.py   tout lancer
```

**Un workspace dans `RL_LEARNING` ?** Pas de problème : `RL_LEARNING` n'est pas lui-même un workspace ROS.
La seule règle est de lancer `colcon build` **depuis `robot_deploy_ros2/`**. Depuis `RL_LEARNING/`, colcon
trouverait le `setup.py` de `my_robot/source/my_robot` et essaierait de le construire.

## 1. Construire

```bash
cd ~/RL_LEARNING/robot_deploy_ros2
source /opt/ros/humble/setup.bash        # pas d'environnement conda actif !
colcon build --symlink-install
source install/setup.bash
```

Tous les paquets nécessaires sont déjà installés sur cette machine (`ros-humble-ros-gz-sim`, `ros-humble-gz-ros2-control`,
`ros-humble-pid-controller`, `ros-humble-joint-state-broadcaster`, `ros-humble-teleop-twist-keyboard`, `ignition-fortress`).

## 2. Lancer la simulation

```bash
ros2 launch go2_rl_deploy go2_rl_gazebo.launch.py              # Gazebo avec interface
ros2 launch go2_rl_deploy go2_rl_gazebo.launch.py rviz:=true   # + RViz
ros2 launch go2_rl_deploy go2_rl_gazebo.launch.py gui:=false   # sans interface
```

Séquence : le robot apparaît couché → `STAND_UP` (2.5 s) → `HOLD` (1 s) → `POLICY` (le réseau contrôle le robot).

Piloter le robot (dans un 2e terminal, après `source install/setup.bash`) :

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard   # i/j/l/, ... ; Maj+touche = latéral ; garder vitesse <= 1.0
```

Test automatique (séquence de consignes + tableau consigne / vitesse mesurée / erreur) :

```bash
ros2 run go2_rl_deploy tracking_test --ros-args -p use_sim_time:=true
```

Si le robot tombe ou s'affaisse, la politique s'arrête (état `FALLEN`). Pour le relever :
`ros2 service call /go2_rl_policy/restart std_srvs/srv/Trigger`

Topics utiles (PlotJuggler / rqt_plot) : `/go2_rl_policy/base_velocity` (mesure), `/go2_rl_policy/command`,
`/go2_rl_policy/action`, `/go2_rl_policy/observation`, `/go2_rl_policy/state`.
Pour tout enregistrer pas à pas : `record_csv:=/chemin/log.csv`.

Arguments principaux : `foot_friction` (0.6), `isaac_inertia` (true), `effort_limit` (23.5, issu de l'entraînement),
`spawn_z`, `world`, `policy_dir`, `policy_params`, `controllers_file`, `sensor_rate`.

## 3. Mettre à jour la politique après un nouvel entraînement

```bash
conda activate env_isaaclab
cd ~/RL_LEARNING/robot_deploy_ros2/src/go2_rl_deploy/scripts
python export_policy.py                 # dernier run + checkpoint le plus élevé de logs/rsl_rl/unitree_go2_flat
python extract_isaac_inertia.py         # seulement si le robot (USD) a changé (~1 min, lance Isaac Sim headless)
conda deactivate
cd ~/RL_LEARNING/robot_deploy_ros2 && colcon build --symlink-install
```

`export_policy.py --run <dossier> --checkpoint model_XXXX.pt` choisit un checkpoint précis.
Le script relit `params/env.yaml` du run (échelle d'action, posture par défaut, gains PD, période de contrôle,
ordre des observations, plages de commandes) et l'écrit dans `policy/policy_meta.json`. Le nœud ROS lit ces valeurs :
il n'y a rien à recopier à la main. Seuls les gains `p`/`d` de `config/go2_controllers.yaml` sont à modifier si vous changez
`stiffness`/`damping`.

## 4. Correspondance Isaac Lab ↔ ROS 2

| Isaac Lab (entraînement) | Déploiement ROS 2 / Gazebo |
|---|---|
| `base_lin_vel` = vitesse du COM de la base, repère base | dérivée de la pose vraie (`/go2/odom`, plugin OdometryPublisher) + ω × r_COM |
| `base_ang_vel` | gyroscope de l'IMU sur `base` (`/go2/imu`) |
| `projected_gravity` = R⁻¹·(0,0,−1) | orientation de `/go2/odom` |
| `velocity_commands` (vx, vy, wz) | `/cmd_vel`, bornée à ±1 comme à l'entraînement |
| `joint_pos` − défaut, `joint_vel`, `last_action` | `/joint_states` (réordonné dans l'ordre Isaac) |
| ordre des articulations | `FL/FR/RL/RR_hip`, puis `_thigh`, puis `_calf` (vérifié dans Isaac Lab) |
| action : q* = q_défaut + 0.25·a, toutes les 0.02 s | même chose, timer 50 Hz en temps simulé |
| actionneur DCMotor explicite : τ = 25(q*−q) − 0.5·q̇, saturé à 23.5 N·m, 200 Hz | `pid_controller` (ros2_control) à 200 Hz, effort ; limite d'effort URDF = 23.5 N·m |
| masse 17.02 kg (voir §5) | `config/isaac_inertial.yaml` appliqué à l'URDF par le launch |

Le MLP (48 → 128 → 128 → 128 → 12, ELU) tourne en numpy (≈ 1 ms). Il a été vérifié identique au TorchScript
exporté par `play.py` (écart 6·10⁻⁶).

## 5. Résultats de validation (7 déc. 2026, `model_37400.pt`)

**Référence Isaac Lab** (même politique, consignes fixes) : vx 0.5 → 0.47, vx 1.0 → 0.99, vy 0.5 → 0.50,
wz 1.0 → 1.00. La politique supporte jusqu'à 15 ms de latence d'action sans dégradation.

**Ce qui a été vérifié comme identique dans Gazebo** : ordre des articulations, observations, posture debout
(la politique se tient de façon asymétrique, cuisse avant gauche ≈ 0, dans Isaac comme dans Gazebo,
hauteur 0.25 m), loi PD, géométries de collision, masses et inerties.

**Découverte importante sur le modèle d'entraînement** : dans le USD, les liens `imu` et `radar` ont une masse
0 et pas de collision. PhysX leur a donc donné la masse par défaut de **1 kg chacun**, le radar étant
sur le nez à x = +0.29 m. Les inerties de tous les liens sont recalculées par PhysX depuis les formes de collision.
Le robot d'entraînement pèse donc 17.0 kg avec le COM avancé, alors que le vrai Go2 pèse environ 15 kg.
Gazebo reproduit ce robot-là (`isaac_inertia:=true`), parce que c'est celui que la politique connaît.

**Gazebo (réglages par défaut)** : quand l'essai se déroule bien, le suivi est bon. Exemple : vx 1.0 → 0.93,
vy 0.5 → 0.50, wz 1.0 → 0.78, erreurs moyennes vx 0.09, vy 0.04, wz 0.13 (entraînement ≈ 0.16 / 0.25).
**Mais le passage de l'arrêt à une marche lente (≈ 0.5 m/s) est fragile** : dans environ 2 essais sur 3,
le robot s'assoit (base à 0.14 m) et ne se relève pas. Ni la latence, ni le bruit d'observation, ni le pas
physique, ni une rampe de consigne n'en sont la cause. La différence vient du moteur de contact
(DART contre PhysX). La politique, entraînée sans aucune randomisation physique, y est trop sensible.

## 6. Recommandations pour un prochain entraînement plus transférable

Dans `my_robot/.../config/my_robot/rough_env_cfg.py` et `velocity_env_cfg.py` :

1. **Friction aléatoire** : `physics_material` utilise actuellement les plages `(0.8, 0.8)` et `(0.6, 0.6)`, c'est-à-dire
   des valeurs fixes. Passer par exemple à `static_friction_range=(0.4, 1.2)`, `dynamic_friction_range=(0.4, 1.0)`.
2. **Poussées** : réactiver `push_robot` (actuellement `None`).
3. **COM aléatoire** : réactiver `base_com` (actuellement `None`).
4. **Gains moteurs aléatoires** : ajouter un événement `randomize_actuator_gains` (Kp/Kd ±20 %).
5. **Postures initiales variées** : `reset_robot_joints.position_range` vaut `(1.0, 1.0)` ; essayer `(0.5, 1.5)`.
6. **Régularisation de la posture** : ajouter une pénalité `joint_deviation_l1` sur les hanches. La politique
   actuelle croise les pattes avant et sature souvent ses actions (|a| jusqu'à 4).
7. **Corriger le USD** : donner une masse réaliste à `imu` et `radar` (≈ 0), ou partir de l'asset Go2 officiel
   d'Isaac Lab, pour que le robot simulé ressemble au vrai Go2.
8. Option : latence d'action aléatoire (0–20 ms) si l'objectif final est le vrai robot.

Après ré-entraînement : `export_policy.py` (+ `extract_isaac_inertia.py` si le USD change), puis `colcon build`
et `tracking_test`.

## 7. Dépannage

- `colcon build` échoue avec des erreurs Python ou empy : désactiver conda (`conda deactivate`).
- Rien ne bouge / `waiting for joint_pd_controller` : vérifier `ros2 control list_controllers`
  (`joint_state_broadcaster` et `joint_pd_controller` doivent être `active`).
- Plusieurs simulations en parallèle : utiliser un `ROS_DOMAIN_ID` et un `IGN_PARTITION` différents.
- `go2_description/launch/*.launch`, `config/` et `xacro/` sont les anciens fichiers ROS 1, conservés pour référence
  mais inutilisés. Pour voir l'URDF dans RViz : `ros2 launch go2_description display.launch.py`.
