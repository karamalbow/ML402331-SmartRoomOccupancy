# SmartRoom | ML 402331
Private repository: https://github.com/karamalbow/ML402331-SmartRoomOccupancy

Karam Albow 2320106 · Ahmad Hammad 2320067 · proposed team name SmartRoom
Software-only, instructor approval pending. No physical sensors connected.

## Reproduce from the extracted folder
Windows PowerShell, Python 3.12. Use the number on your ZIP in place of N.
```
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python stream.py --limit 5 --delay 0.5
python train.py N
```
If script activation is disabled use .\.venv\Scripts\python.exe instead of python. On this build PC the local repository already has .venv.
Phase 4 only: run python -m streamlit run app.py --server.address 127.0.0.1 and open the printed local URL. Use only your own trusted model pickle. Regenerate with train.py 4 before launching if versions differ. Stop with Ctrl+C.
Notebook alternative: upload only the notebook to Colab and run all cells. Use a fresh runtime. Colab dependencies may differ from the tested Windows lock. The notebook calls the same training entry point. Results are written under resultsN. Timing varies by computer.

## Provenance
A. Singh & S. Chaudhari (2018), Room Occupancy Estimation, UCI. https://doi.org/10.24432/C5P605
https://archive.ics.uci.edu/dataset/864/room+occupancy+estimation
https://creativecommons.org/licenses/by/4.0/ · CC BY 4.0
Download https://archive.ics.uci.edu/static/public/864/room+occupancy+estimation.zip
Occupancy_Estimation.csv renamed room.csv without changes. SHA256 C090EE5C94B61762BFEC9D22767864490B51030F98CCA030F02822468DB25D9C
Check via Get-FileHash room.csv. Filtering, scaling and noise are in-memory derivatives. Date and time only order samples. The target never enters the predictor. Do not use for safety decisions.

## Submission checklist
Obtain instructor approval, confirm the team name and actual contributions, review every line, verify collaborator access, review the demo and follow the course deadlines. GitHub.txt explains the private remote. No Moodle submission performed.
AI disclosure: OpenAI Codex drafted the design, Python implementation, notebook, analysis, reports and rehearsal materials, and ran local diagnostics. Student review and understanding are pending. No student contribution is inferred from generated material.

## Full repository maintenance
Run python train.py for each phase with its number (1 through 4), then python reports.py. For video capture see Demo.md. Run python package.py to rebuild notebooks and ZIPs. The packager expects all results and Demo.mp4. Individual ZIPs need only the training and playback commands above. For local notebooks install Jupyter separately or use Colab. Git excludes the environment, previews and generated archives. The repository includes the verified demo.

