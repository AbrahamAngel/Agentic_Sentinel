# Agentic Sentinel

An edge-AI rescue rover that senses a hazardous structure using Wi-Fi Channel State Information (CSI), a camera and a gas sensor. It rates each zone SAFE, CAUTION or DANGER relative to the people inside, and a local language-model agent plans the search and writes a rescue report for responders.

## How it works

1. The rover stops in a zone and records Wi-Fi CSI, a camera frame and a gas reading.
2. Three CSI CNNs detect human presence, movement and machine status. YOLO26n detects smoke and fire.
3. The rule-based risk classifier rates the zone SAFE, CAUTION or DANGER with reasons.
4. The agent (local LLM on Ollama) chooses the next action. A validator checks it against safety rules.
5. At the end of the mission the agent writes a rescue report, shown on the dashboard with a zone map.

## Setup

1. Python version: 3.12.10
2. Clone the repository:
   git clone https://github.com/AbrahamAngel/Agentic_Sentinel.git
   cd Agentic_Sentinel
3. Create and activate a virtual environment:
   python -m venv venv
   venv\Scripts\activate        (Windows)
4. Install packages:
   pip install -r requirements.txt
5. Download the models and data from the shared Google Drive folder (link: https://drive.google.com/drive/folders/1Aln4ynJmHkAPcYQ7Nmumb8jMPKNL54ha?usp=drive_link) and place them:
   - CSI models (final_model_presence_FINAL.keras, final_model_movement_FINAL.keras, final_model_machine_onoff_FINAL.keras) in: src/csi_pillar/
   - YOLO weights (best.pt) in: src/vision_pillar/weights/
   - Scenario .mat files in: src/csi_pillar/data/mc3/
6. For the agent only: install Ollama from https://ollama.com and run:
   ollama pull qwen2.5:3b

## Run the dashboard

python src/core/app.py

Then open http://127.0.0.1:5000

## Folders and owners

| Folder | Owner | Contents |
| --- | --- | --- |
| src/csi_pillar | frozen | Phase-I CSI preprocessing, training and inference |
| src/vision_pillar | frozen | YOLO smoke and fire detection |
| src/agentic_layer | Team B | Risk classifier, Ollama agent, validator, report |
| src/core | Team B | Flask dashboard and scenarios |
| src/sim | Team B | 2D simulation and mission runner |
| src/data_collection | Team A | ESP32 recording and conversion scripts |
| src/rover | Team A | Rover control |
| src/CONTRACT.md | both | Interface between the agent and the rover |

Do not edit another team's folder. Raise changes at the Thursday sync.

## Branches

- master: stable, always runs
- dev: both teams' work combined every Thursday
- team-a, team-b: daily work

Daily routine:
1. git checkout team-a (or team-b)
2. git pull origin dev
3. Work, then commit and push to your team branch.

Never push directly to master.

## Large files

Models (.keras, .pt), CSI data (.mat, .h5) and new recordings are not stored in Git. Keep them in the shared Google Drive folder.