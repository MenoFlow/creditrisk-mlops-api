import os
import csv
import random
import urllib.request

def download_and_setup_data():
    """
    Télécharge le jeu de données de risque de crédit (German Credit Dataset) sans dépendance externe
    et génère 2 fichiers :
    1. data/raw/credit_train.csv  (Données Baseline pour entraînement/test)
    2. data/raw/credit_drifted.csv (Données simulant une crise macro-économique)
    """
    os.makedirs("data/raw", exist_ok=True)
    
    url = "https://raw.githubusercontent.com/selva86/datasets/master/GermanCredit.csv"
    print(f"📥 Téléchargement des données depuis : {url}")
    
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req) as response:
        lines = [line.decode('utf-8') for line in response.readlines()]
    
    reader = list(csv.reader(lines))
    header = reader[0]
    rows = reader[1:]
    
    print(f"✅ Données téléchargées avec succès ! {len(rows)} lignes et {len(header)} colonnes.")
    
    # 1. Enregistrement du jeu de données Baseline (credit_train.csv)
    train_path = "data/raw/credit_train.csv"
    with open(train_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"📄 Données Baseline enregistrées dans : {train_path}")
    
    # 2. Enregistrement du jeu de données Drifted (credit_drifted.csv)
    # Modification artificielle des variables "Duration" et "Amount" pour simuler une crise
    duration_idx = header.index("Duration") if "Duration" in header else -1
    amount_idx = header.index("Amount") if "Amount" in header else -1
    age_idx = header.index("Age") if "Age" in header else -1
    
    drifted_rows = []
    random.seed(42)
    
    for row in rows:
        new_row = list(row)
        if duration_idx != -1:
            new_row[duration_idx] = str(int(int(new_row[duration_idx]) * 1.35))
        if amount_idx != -1:
            new_row[amount_idx] = str(int(int(new_row[amount_idx]) * 1.25))
        if age_idx != -1:
            new_age = max(18, min(80, int(new_row[age_idx]) + random.randint(-3, 8)))
            new_row[age_idx] = str(new_age)
        drifted_rows.append(new_row)
        
    drift_path = "data/raw/credit_drifted.csv"
    with open(drift_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(drifted_rows)
    print(f"⚠️ Données de crise (Drift) enregistrées dans : {drift_path}")

if __name__ == "__main__":
    download_and_setup_data()
