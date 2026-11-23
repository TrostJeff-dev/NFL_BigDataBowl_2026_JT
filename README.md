# NFL Big Data Bowl 2027

Notebook and tracking visualizer for exploring NFL Big Data Bowl 2027 player,
combine, and game-tracking data.

## Setup

1. Clone this repository and open the project folder in VS Code.
2. Create and activate a Python environment, then install the dependencies:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. Open `NFL_Big_Data_Bowl.ipynb` and select that environment as the notebook
   kernel.

## Data files

The smaller CSV files are included in this repository. The following files are
not tracked because each exceeds GitHub's 100 MB file limit:

- `game_tracking_2023.csv`
- `game_tracking_2024.csv`
- `game_tracking_2025.csv`
- `player_play.csv`

To run the notebook, download the NFL Big Data Bowl 2027 competition files from
[Kaggle](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027) (Kaggle
account and acceptance of competition rules may be required). The notebook
contains an optional `kagglehub` download example. Copy the four omitted CSV
files into this project folder alongside the included CSVs. Keep these large
files local; `.gitignore` prevents them from being committed accidentally.
