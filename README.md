<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&height=210&color=0:070A10,55:0B2A33,100:0FB5A0&text=RL%20Learning%20%C2%B7%20Unitree%20Go2&fontColor=E8F3F1&fontSize=44&fontAlignY=36&desc=Isaac%20Lab%20%C2%B7%20PPO%20%E2%86%92%20ROS%202%20%C2%B7%20Gazebo&descAlignY=57&descSize=17&animation=fadeIn" alt="RL Learning · Unitree Go2 : Isaac Lab · PPO → ROS 2 · Gazebo" width="100%" />

<p>
  <img src="https://img.shields.io/badge/Isaac%20Lab-RL-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="Isaac Lab RL" />
  <img src="https://img.shields.io/badge/PyTorch-PPO-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch PPO" />
  <img src="https://img.shields.io/badge/ROS%202-Humble-22314E?style=flat-square&logo=ros&logoColor=white" alt="ROS 2 Humble" />
  <img src="https://img.shields.io/badge/ros2__control-PD%20200%20Hz-0F766E?style=flat-square" alt="ros2_control PD 200 Hz" />
  <img src="https://img.shields.io/badge/Gazebo-Fortress-F58113?style=flat-square" alt="Gazebo Fortress" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
</p>

<p><b><a href="https://lacinasidibe114-sudo.github.io/lacina-portfolio/">Portfolio</a> · <a href="https://github.com/lacinasidibe114-sudo">Tous mes projets</a></b></p>

<img src="docs/go2_demo.gif" alt="Le Go2 marche dans Isaac Lab (37 400 itérations, vue d'ensemble puis gros plan), puis dans Gazebo sous ROS 2" width="640" />

<sub>Isaac Lab après 37 400 itérations · gros plan · même politique dans Gazebo sous ROS 2</sub>

</div>

## En bref

Une politique de marche pour le quadrupède **Unitree Go2**, entraînée par **apprentissage par renforcement** dans **Isaac Lab**, puis sortie de son simulateur pour tourner sous **ROS 2 Humble** dans **Gazebo**.

- **Entraînement** (`my_robot/`) : extension Isaac Lab, algorithme **PPO** de RSL-RL, **1 024 robots en parallèle sur sol plat**, **37 400 itérations** en cinq sessions reprises. Le robot apprend à suivre une consigne de vitesse (avant, latérale, rotation).
- **Déploiement** (`robot_deploy_ros2/`) : la politique exportée tourne dans un nœud ROS 2 à **50 Hz**. Elle envoie ses cibles articulaires à un régulateur PD **ros2_control** à **200 Hz**, avec les mêmes gains et la même limite de couple qu'à l'entraînement.

## Résultats

Suivi de la consigne de vitesse par la politique à 37 400 itérations (mesures du 7 décembre 2026) :

| Consigne | Isaac Lab | Gazebo (essai réussi) |
|---|---|---|
| avant, 1,0 m/s | 0,99 m/s | 0,93 m/s |
| latéral, 0,5 m/s | 0,50 m/s | 0,50 m/s |
| rotation, 1,0 rad/s | 1,00 rad/s | 0,78 rad/s |

Le réseau exécuté en numpy dans le nœud ROS 2 donne les mêmes sorties que le modèle PyTorch exporté par `play.py` (écart maximal 6·10⁻⁶). Détail des essais : [`robot_deploy_ros2/README.md`](robot_deploy_ros2/README.md).

## Du simulateur d'entraînement à ROS 2

```mermaid
flowchart TB
    subgraph TRAIN["my_robot · entraînement dans Isaac Lab"]
        direction LR
        ENV["Isaac Sim<br/>1 024 Go2 en parallèle"] -->|"48 observations"| PPO["PPO · RSL-RL<br/>MLP 128-128-128"]
        PPO -->|"12 cibles articulaires"| ENV
    end
    TRAIN -->|"model_37400.pt"| EXP["export_policy.py<br/>policy.npz + policy_meta.json"]
    EXP --> DEPLOY
    subgraph DEPLOY["robot_deploy_ros2 · déploiement sous ROS 2 Humble"]
        direction LR
        NODE["go2_rl_policy · 50 Hz<br/>MLP numpy, consigne /cmd_vel"] -->|"cibles articulaires"| PD["pid_controller<br/>ros2_control · 200 Hz"]
        PD -->|"couples ≤ 23,5 N·m"| GZ["Gazebo Fortress<br/>Go2 simulé"]
        GZ -->|"IMU, odométrie, joint_states"| NODE
    end
```

| Côté Isaac Lab (entraînement) | Côté ROS 2 / Gazebo (déploiement) |
|---|---|
| Observations : vitesses de la base, gravité projetée, consigne, positions et vitesses articulaires, dernière action | Reconstruites à partir de `/go2/imu`, `/go2/odom` et `/joint_states`, remises dans l'ordre des articulations d'Isaac |
| Action : q* = q<sub>défaut</sub> + 0,25 · a, toutes les 0,02 s | Même calcul, minuterie à 50 Hz en temps simulé |
| Actionneur DCMotor : Kp 25, Kd 0,5, couple limité à 23,5 N·m | `pid_controller` en effort à 200 Hz, mêmes gains, même limite dans l'URDF |
| Robot simulé de 17 kg (masse par défaut donnée par PhysX à deux liens sans masse) | Masses et inerties d'Isaac appliquées à l'URDF (`isaac_inertia:=true`) |

Tout ce qui vient de l'entraînement (ordre des articulations, posture par défaut, échelle d'action, période de contrôle, plages de consigne) est lu dans `policy_meta.json`, écrit par `export_policy.py` à partir de la configuration du run. Rien n'est recopié à la main.

## Limites actuelles

- **Démarche encore imparfaite.** Une patte avant reste tendue, le genou près du sol, et le robot s'appuie surtout sur les trois autres. Il garde exactement la même démarche dans Isaac Lab et dans Gazebo : le passage d'un simulateur à l'autre fonctionne, la limite vient de l'entraînement.
- **Consignes brusques.** Après une suite rapide de marche arrière, virage et demi-tour, cette patte mal posée ne retient plus le robot et il tombe. Le nœud détecte la chute (base sous 0,17 m pendant 1 s, ou inclinaison de plus de 60°) et coupe la politique par sécurité.
- **Aucune variation physique à l'entraînement** : friction fixe, pas de poussées, centre de masse fixe. La politique est donc sensible aux différences de contact entre les deux simulateurs.

## Prochaines étapes

1. Poursuivre l'entraînement sur davantage d'itérations.
2. Reward shaping : récompenser un pas bien levé et l'appui sur les quatre pattes, pénaliser la posture de travers des hanches.
3. Randomisation de domaine : friction, poussées, centre de masse, gains moteurs.
4. Terrain accidenté avec curriculum (tâche `Template-My-Robot-Rough-v0`, déjà configurée).
5. Refaire exactement le même test dans Gazebo, avant / après.

## Structure

```text
RL_LEARNING/
├── my_robot/                                  # entraînement : extension Isaac Lab
│   ├── scripts/rsl_rl/train.py · play.py
│   └── source/my_robot/my_robot/
│       ├── assets/robot/unitree.py            # Go2, actionneurs DCMotor
│       └── tasks/manager_based/locomotion/velocity/
│           ├── velocity_env_cfg.py            # scène, observations, actions, événements
│           ├── mdp/                           # récompenses, terminaisons, curriculum
│           └── config/my_robot/               # tâches plat / accidenté, agents PPO
├── robot_deploy_ros2/                         # déploiement : workspace ROS 2 Humble
│   └── src/
│       ├── go2_description/                   # URDF et maillages du Go2 (portés de ROS 1)
│       └── go2_rl_deploy/
│           ├── go2_rl_deploy/policy_node.py   # observations → réseau → cibles articulaires
│           ├── go2_rl_deploy/tracking_test.py # test automatique du suivi de vitesse
│           ├── scripts/export_policy.py       # checkpoint .pt → policy.npz + policy_meta.json
│           ├── policy/                        # politique exportée (37 400 itérations)
│           └── config/ · urdf/ · worlds/ · launch/
└── docs/go2_demo.gif
```

## Démarrage rapide

### 1. Entraîner dans Isaac Lab

Prérequis : [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) installé et un GPU NVIDIA. Lancer les scripts depuis `my_robot/` : les checkpoints sont écrits dans `my_robot/logs/rsl_rl/unitree_go2_flat/`.

```bash
git clone https://github.com/lacinasidibe114-sudo/RL_LEARNING.git
cd RL_LEARNING/my_robot
python -m pip install -e source/my_robot          # dans l'environnement Python d'Isaac Lab

python scripts/list_envs.py                        # vérifier que les tâches sont enregistrées
python scripts/rsl_rl/train.py --task Template-My-Robot-Flat-v0 --num_envs 1024 --headless
python scripts/rsl_rl/play.py  --task Template-My-Robot-Flat-Play-v0 --num_envs 16
```

Reprendre un entraînement : ajouter `--resume --load_run <dossier_du_run> --checkpoint model_XXXX.pt` à la commande `train.py`.

### 2. Déployer dans Gazebo avec ROS 2

Prérequis : ROS 2 Humble et Gazebo Fortress. Construire **depuis `robot_deploy_ros2/`** (jamais depuis la racine), sans environnement conda actif.

```bash
cd RL_LEARNING/robot_deploy_ros2                 # depuis le dossier où le dépôt a été cloné
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -y
colcon build --symlink-install
source install/setup.bash

ros2 launch go2_rl_deploy go2_rl_gazebo.launch.py             # ajouter rviz:=true ou gui:=false
```

Le robot apparaît couché, se lève (`STAND_UP`), tient la pose (`HOLD`), puis la politique prend la main (`POLICY`). Dans un second terminal (après `source install/setup.bash`) :

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard           # piloter au clavier, vitesse ≤ 1
ros2 run go2_rl_deploy tracking_test --ros-args -p use_sim_time:=true   # test automatique du suivi
ros2 service call /go2_rl_policy/restart std_srvs/srv/Trigger           # relancer après une chute
```

### 3. Déployer un nouveau checkpoint

Depuis la racine `RL_LEARNING/` :

```bash
conda activate env_isaaclab                        # l'environnement d'Isaac Lab
python robot_deploy_ros2/src/go2_rl_deploy/scripts/export_policy.py     # dernier run, checkpoint le plus élevé
conda deactivate
cd robot_deploy_ros2 && colcon build --symlink-install
```

`export_policy.py --run <dossier> --checkpoint model_XXXX.pt` choisit un checkpoint précis. Les options du lancement, la correspondance détaillée des observations et le dépannage sont dans [`robot_deploy_ros2/README.md`](robot_deploy_ros2/README.md).

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&section=footer&height=110&color=0:0FB5A0,45:0B2A33,100:070A10" width="100%" alt="" />

<sub><b>Lacina Sidibé</b> · Étudiant ingénieur en Robotique, Cobotique et IA · <a href="https://lacinasidibe114-sudo.github.io/lacina-portfolio/">Portfolio</a> · en recherche de PFE 2027</sub>

</div>
