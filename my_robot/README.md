<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&height=210&color=0:070A10,55:0B2A33,100:0FB5A0&text=Go2%20Locomotion%20RL&fontColor=E8F3F1&fontSize=46&fontAlignY=36&desc=Isaac%20Lab%20%C2%B7%20PPO%20%C2%B7%20Unitree%20Go2&descAlignY=57&descSize=17&animation=fadeIn" alt="Go2 Locomotion RL : Isaac Lab · PPO · Unitree Go2" width="100%" />

<p>
  <img src="https://img.shields.io/badge/Isaac%20Lab-RL-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="Isaac Lab RL" />
  <img src="https://img.shields.io/badge/Isaac%20Sim-simulation-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="Isaac Sim simulation" />
  <img src="https://img.shields.io/badge/PyTorch-PPO-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch PPO" />
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
</p>

<p><b><a href="https://lacinasidibe114-sudo.github.io/lacina-portfolio/">Portfolio</a> · <a href="https://github.com/lacinasidibe114-sudo">Tous mes projets</a></b></p>

</div>

> Partie **entraînement** du dépôt [RL_LEARNING](../README.md). Les résultats, le déploiement sous ROS 2 dans Gazebo et le démarrage complet sont dans le [README principal](../README.md).

## En bref

Extension **Isaac Lab** pour entraîner par **apprentissage par renforcement** une politique de locomotion du quadrupède **Unitree Go2**. Le robot apprend à suivre une consigne de vitesse (linéaire et angulaire) sur sol plat puis sur terrain accidenté, avec l'algorithme **PPO** de RSL-RL et des milliers d'environnements simulés en parallèle sur GPU.

Le projet est construit à partir du gabarit officiel Isaac Lab, puis adapté : configuration du robot, récompenses, curriculum de terrain et hyperparamètres d'entraînement.

## Tâches enregistrées

| Identifiant Gym | Terrain | Réseau acteur/critique | Itérations |
|---|---|---|---|
| `Template-My-Robot-Flat-v0` | Plat | 128 × 128 × 128 | 300 |
| `Template-My-Robot-Rough-v0` | Accidenté (curriculum) | 512 × 256 × 128 | 1 500 |
| `…-Flat-Play-v0` · `…-Rough-Play-v0` | Évaluation | — | — |

## Façonnage des récompenses (terrain accidenté)

| Terme | Poids | Effet recherché |
|---|---|---|
| `track_lin_vel_xy_exp` | **1,5** | Suivre la vitesse linéaire demandée |
| `track_ang_vel_z_exp` | **0,75** | Suivre la vitesse de rotation demandée |
| `feet_air_time` | 0,01 | Encourager de vrais pas plutôt que le glissement |
| `dof_torques_l2` | −2·10⁻⁴ | Limiter l'effort moteur |
| `dof_acc_l2` | −2,5·10⁻⁷ | Lisser les mouvements articulaires |

Les poussées aléatoires sont désactivées et le terrain est mis à l'échelle de la taille du Go2.

## Boucle d'apprentissage

```mermaid
flowchart LR
    ENV["Isaac Sim<br/>N environnements Go2 en parallèle"] -->|"observations<br/>vitesses, gravité, articulations, hauteur du terrain"| POL["Politique PPO<br/>RSL-RL"]
    POL -->|"actions<br/>positions articulaires"| ENV
    ENV -->|"récompenses"| PPO["Mise à jour PPO<br/>24 pas / env / itération"]
    PPO --> POL
    CUR["Curriculum<br/>difficulté du terrain"] --> ENV
```

## Structure

```text
my_robot/
├── scripts/
│   ├── rsl_rl/train.py · play.py      # entraînement et évaluation
│   ├── list_envs.py
│   └── zero_agent.py · random_agent.py
└── source/my_robot/my_robot/
    ├── assets/robot/unitree.py        # configuration de l'articulation Go2 (moteurs DC)
    └── tasks/manager_based/locomotion/velocity/
        ├── velocity_env_cfg.py        # scène, observations, actions, événements
        ├── mdp/                       # récompenses, terminaisons, curriculum
        └── config/my_robot/           # variantes plat / accidenté + agents PPO
```

## Démarrage rapide

Prérequis : [Isaac Lab](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) installé (conda ou uv) et un GPU NVIDIA.

```bash
git clone https://github.com/lacinasidibe114-sudo/RL_LEARNING.git
cd RL_LEARNING/my_robot
python -m pip install -e source/my_robot

python scripts/list_envs.py                                         # vérifier l'enregistrement des tâches
python scripts/rsl_rl/train.py --task=Template-My-Robot-Flat-v0 --headless
python scripts/rsl_rl/play.py  --task=Template-My-Robot-Flat-Play-v0
```

Utilisez `FULL_PATH_TO_isaaclab.sh -p` à la place de `python` si Isaac Lab n'est pas installé dans votre environnement Python.

<details>
<summary><b>Configurer VS Code et l'extension Omniverse</b></summary>

- **VS Code** : `Ctrl+Shift+P` → `Tasks: Run Task` → `setup_python_env`, puis indiquer le chemin d'installation d'Isaac Sim. Le fichier `.vscode/.python.env` généré améliore l'autocomplétion.
- **Extension Omniverse** : dans `Window → Extensions`, ajouter le dossier `source` de ce dépôt aux chemins de recherche, rafraîchir, puis activer l'extension dans la catégorie *Third Party*.
- **Formatage** : `pip install pre-commit && pre-commit run --all-files`.

</details>

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&section=footer&height=110&color=0:0FB5A0,45:0B2A33,100:070A10" width="100%" alt="" />

<sub><b>Lacina Sidibé</b> · Étudiant ingénieur en Robotique, Cobotique et IA · <a href="https://lacinasidibe114-sudo.github.io/lacina-portfolio/">Portfolio</a> · en recherche de PFE 2027</sub>

</div>
