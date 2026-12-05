import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import mean_squared_error, r2_score
from rdkit import Chem
from rdkit.Chem import Descriptors

def prepare_data(csv_filename):
    print(f"\n--- {csv_filename} işleniyor ---")
    try:
        # Doğrudan CSV içindeki SMILES ve diğer sütunları okuyoruz
        df = pd.read_csv(csv_filename, quotechar='"', on_bad_lines='skip')
    except FileNotFoundError:
        print(f"Hata: {csv_filename} bulunamadı!")
        return None

    df.columns = df.columns.str.strip()
    
    # RDKit Özellikleri Hesaplama (Doğrudan CSV'deki 'smiles' sütununu kullanarak)
    descriptors = []
    for smiles in df['smiles']:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol:
            desc = {
                'MolLogP': Descriptors.MolLogP(mol),
                'MW': Descriptors.MolWt(mol),
                'TPSA': Descriptors.TPSA(mol),
                'HBD': Descriptors.NumHDonors(mol),
                'HBA': Descriptors.NumHAcceptors(mol),
                'RotBonds': Descriptors.NumRotatableBonds(mol)
            }
            descriptors.append(desc)
        else:
            descriptors.append(None)
            
    desc_df = pd.DataFrame(descriptors)
    final_df = pd.concat([df, desc_df], axis=1).dropna()
    return final_df

# 1. VERİLERİ HAZIRLA
hayvan_df = prepare_data("hayvan_pe.csv")
bitki_df = prepare_data("bitki_pe.csv")

feature_cols = ['MolLogP', 'MW', 'TPSA', 'HBD', 'HBA', 'RotBonds']

def train_and_explain(df, title, filename_prefix):
    if df is None or len(df) < 5:
        print(f"{title} için yeterli veri yok!")
        return None, None
        
    X = df[feature_cols]
    y = df['permeability_value']
    
    # XGBoost Regresyon Modeli
    model = xgb.XGBRegressor(
        n_estimators=50, 
        learning_rate=0.08, 
        max_depth=2, 
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    
    # 5-Fold Cross-Validation (Çapraz Doğrulama) ile kararlı test skorları
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_cv = cross_val_predict(model, X, y, cv=kf)
    
    r2 = r2_score(y, y_pred_cv)
    rmse = np.sqrt(mean_squared_error(y, y_pred_cv))
    
    print(f"\n[{title}] 5-Fold CV R2 Skoru: {r2:.3f}")
    print(f"[{title}] 5-Fold CV RMSE: {rmse:.3f}")
    
    # SHAP Analizi için tüm veriyle final modeli eğit
    model.fit(X, y)
    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)
    
    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_values, X, show=False)
    plt.title(f"{title} - SHAP Analizi", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{filename_prefix}_shap.png", dpi=300)
    plt.close()
    print(f"Grafik kaydedildi: {filename_prefix}_shap.png")
    
    return model, shap_values

# 2. MODEL 1 & MODEL 2 EĞİTİMİ
model_hayvan, shap_hayvan = train_and_explain(hayvan_df, "Model 1: Hayvan Zarı (PAMPA)", "hayvan")
model_bitki, shap_bitki = train_and_explain(bitki_df, "Model 2: Bitki Kütikulası", "bitki")

# 3. MODEL 3: KARŞILAŞTIRMALI ANALİZ (ORTAK MOLEKÜLLER)
if hayvan_df is not None and bitki_df is not None:
    print("\n--- Model 3: Karşılaştırmalı Analiz Başlatılıyor ---")
    merged_df = pd.merge(
        hayvan_df[['compound_name', 'permeability_value', 'reference', 'MolLogP', 'TPSA', 'MW']], 
        bitki_df[['compound_name', 'permeability_value', 'reference']], 
        on='compound_name', 
        suffixes=('_Hayvan', '_Bitki')
    )
    
    # Geçirgenlik Farkı (Delta Pe) Hesaplama
    merged_df['Delta_Pe'] = merged_df['permeability_value_Hayvan'] - merged_df['permeability_value_Bitki']
    merged_df.to_csv("karsilastirma_sonuclari.csv", index=False)
    print(f"Ortak molekül sayısı: {len(merged_df)}")
    print("Karşılaştırma tablosu kaydedildi: karsilastirma_sonuclari.csv")
    
    # SHAP Özellik Önemleri Karşılaştırma Grafiği
    hayvan_imp = np.abs(shap_hayvan.values).mean(axis=0)
    bitki_imp = np.abs(shap_bitki.values).mean(axis=0)
    
    x = np.arange(len(feature_cols))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width/2, hayvan_imp, width, label='Hayvan Zarı (PAMPA)', color='#1f77b4')
    ax.bar(x + width/2, bitki_imp, width, label='Bitki Kütikulası', color='#2ca02c')
    
    ax.set_ylabel('Ortalama |SHAP Değeri| (Özellik Önemi)')
    ax.set_title('Model 3: Hayvan Zarı ve Bitki Kütikulası Özellik Önemleri Karşılaştırması')
    ax.set_xticks(x)
    ax.set_xticklabels(feature_cols)
    ax.legend()
    plt.tight_layout()
    plt.savefig("model3_karsilastirma.png", dpi=300)
    plt.close()
    print("Karşılaştırma grafiği kaydedildi: model3_karsilastirma.png")

print("\nTüm modeller ve analizler başarıyla tamamlandı!")