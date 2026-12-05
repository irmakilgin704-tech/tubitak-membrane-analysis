import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from rdkit import Chem
from rdkit.Chem import Descriptors, AllChem
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
import shap

# Sayfa Yapılandırması
st.set_page_config(
    page_title="Karşılaştırmalı Pe ve Parmak İzi Analizi",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 TÜBİTAK 2204: Bitki Kütikulası ve Hayvan Membranı Geçirgenlik Analizi")
st.markdown("Bu uygulama; RDKit fizikokimyasal deskriptörleri, **Morgan Parmak İzi (Fingerprint)** vektörleri, XGBoost makine öğrenmesi ve SHAP model açıklamalarıyla membran geçirgenliğini analiz eder.")

# Veri Setlerini Yükleme
@st.cache_data
def load_data():
    try:
        df_hayvan = pd.read_csv("hayvan_pe.csv")
        df_bitki = pd.read_csv("bitki_pe.csv")
        return df_hayvan, df_bitki
    except Exception as e:
        st.error(f"Veri setleri yüklenirken hata oluştu: {e}")
        return None, None

df_hayvan, df_bitki = load_data()

if df_hayvan is not None and df_bitki is not None:
    # Gelişmiş Özellik ve Parmak İzi (Fingerprint) Çıkarma Fonksiyonu
    def add_advanced_features(df):
        logps, tpsas, mws, n_atoms = [], [], [], []
        fps = []
        valid_indices = []
        
        for idx, row in df.iterrows():
            mol = Chem.MolFromSmiles(str(row['smiles']).strip())
            if mol is not None:
                try:
                    # Fizikokimyasal Özellikler
                    logps.append(Descriptors.MolLogP(mol))
                    tpsas.append(Descriptors.TPSA(mol))
                    mws.append(Descriptors.MolWt(mol))
                    n_atoms.append(mol.GetNumHeavyAtoms())
                    
                    # Morgan Fingerprint (Radius=2, 128 bit özet vektör)
                    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=128)
                    fp_arr = np.zeros((1,))
                    AllChem.DataStructs.ConvertToNumpyArray(fp, fp_arr)
                    fps.append(fp_arr)
                    
                    valid_indices.append(idx)
                except:
                    continue
                    
        df_out = df.iloc[valid_indices].copy()
        df_out['MolLogP'] = logps
        df_out['TPSA'] = tpsas
        df_out['MolWt'] = mws
        df_out['HeavyAtoms'] = n_atoms
        
        # Fingerprint bitlerini DataFrame sütunları olarak ekleme
        fp_df = pd.DataFrame(fps, index=df_out.index)
        fp_df.columns = [f"FP_{i}" for i in range(fp_df.shape[1])]
        df_out = pd.concat([df_out, fp_df], axis=1)
        
        return df_out

    df_hayvan = add_advanced_features(df_hayvan)
    df_bitki = add_advanced_features(df_bitki)

    # Kenar Çubuğu (Sidebar)
    st.sidebar.header("🎛️ Analiz Modülleri")
    menu = st.sidebar.selectbox(
        "Mod Seçin",
        ["Veri Seti Önizleme", "Membran Karşılaştırma & Bilimsel Yorum", "XGBoost & SHAP Model Eğitimi"]
    )

    if menu == "Veri Seti Önizleme":
        st.subheader("📊 50x50 Molekül Veri Setleri ve Parmak İzi Özellikleri")
        tab1, tab2 = st.tabs(["Hayvan Veri Seti (PAMPA)", "Bitki Kütikula Veri Seti"])
        with tab1:
            st.write(f"Geçerli Molekül Sayısı: {len(df_hayvan)}")
            st.dataframe(df_hayvan[['compound_name', 'permeability_value', 'MolLogP', 'TPSA', 'reference']])
        with tab2:
            st.write(f"Geçerli Molekül Sayısı: {len(df_bitki)}")
            st.dataframe(df_bitki[['compound_name', 'permeability_value', 'MolLogP', 'TPSA', 'reference']])

    elif menu == "Membran Karşılaştırma & Bilimsel Yorum":
        st.subheader("🔬 Hayvan ve Bitki Geçirgenlik Karşılaştırması & Mekanizma Analizi")
        
        merged = pd.merge(
            df_hayvan[['compound_name', 'permeability_value', 'MolLogP', 'TPSA']],
            df_bitki[['compound_name', 'permeability_value']],
            on='compound_name',
            suffixes=('_hayvan', '_bitki')
        )
        
        selected_comp = st.selectbox("Molekül Seçin:", merged['compound_name'].unique())
        if selected_comp:
            row = merged[merged['compound_name'] == selected_comp].iloc[0]
            c1, c2, c3 = st.columns(3)
            c1.metric("Molekül", row['compound_name'])
            c2.metric("Hayvan Log Pe", f"{row['permeability_value_hayvan']:.2f}")
            c3.metric("Bitki Log Pe", f"{row['permeability_value_bitki']:.2f}")
            
            # Dinamik Bilimsel Yorum Mekanizması
            st.markdown("### 🧬 Detaylı Bilimsel Yorum & Mekanizma Analizi")
            logp = row['MolLogP']
            diff = row['permeability_value_hayvan'] - row['permeability_value_bitki']
            
            if logp > 2.5:
                interpretation = f"**{selected_comp}**, yüksek lipofilikliğe (MolLogP: {logp:.2f}) sahip olduğu için hem hayvan membranının fosfolipid çift katmanını hem de bitki kütikulasının mumsu cutin tabakasını nispeten yüksek hızda geçebilmektedir. İki membran arasındaki geçiş direnci makası bu gruptaki lipofilik ajanlarda daralmaktadır."
            elif logp < 0:
                interpretation = f"**{selected_comp}**, yüksek polariteye ve düşük lipofilikliğe (MolLogP: {logp:.2f}) sahiptir. Bitki kütikulası hidrofobik bariyer yapısı nedeniyle bu molekülün geçişini güçlü bir şekilde kısıtlar (Log Pe farkı: {diff:.2f} birim). Hayvan zarı ise polar moleküllere karşı bitkiye kıyasla daha esnek bir geçiş profili sunabilmektedir."
            else:
                interpretation = f"**{selected_comp}**, orta düzeyde lipofilik özellik sergilemektedir. Kütikula ve PAMPA zarı arasındaki geçirgenlik dengesi, molekülün uzaysal konformasyonu ve hidrojen bağ yapıcı fonksiyonel gruplarıyla doğrudan şekillenmektedir."
            
            st.info(interpretation)

        st.markdown("### Tüm Moleküllerin Dağılım Grafiği")
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.scatterplot(data=merged, x='MolLogP', y='permeability_value_hayvan', label='Hayvan (PAMPA)', ax=ax, color='blue', s=80, alpha=0.7)
        sns.scatterplot(data=merged, x='MolLogP', y='permeability_value_bitki', label='Bitki Kütikulası', ax=ax, color='green', s=80, alpha=0.7)
        ax.set_xlabel("MolLogP (Lipofiliklik)")
        ax.set_ylabel("Log Permeability (Pe)")
        ax.legend()
        st.pyplot(fig)

    elif menu == "XGBoost & SHAP Model Eğitimi":
        st.subheader("🤖 Parmak İzi Destekli Yapay Zeka Tahmini ve Performans Analizi")
        
        target_choice = st.radio("Hangi membran modelini eğitmek istiyorsun?", ["Bitki Kütikulası", "Hayvan Membranı"])
        target_df = df_bitki if target_choice == "Bitki Kütikulası" else df_hayvan
        
        feature_cols = ['MolLogP', 'TPSA', 'MolWt', 'HeavyAtoms'] + [f"FP_{i}" for i in range(128)]
        X = target_df[feature_cols]
        y = target_df['permeability_value']
        
        if len(X) > 5:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            model = XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
            model.fit(X_train, y_train)
            
            # Tahmin ve Metrik Hesaplama ($R^2$ ve RMSE)
            y_pred = model.predict(X_test)
            r2 = model.score(X_test, y_test)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            # Başarı Metriklerini Gösterme
            col1, col2 = st.columns(2)
            col1.metric("Model Test Başarı Skoru (R²)", f"{r2:.2f}")
            col2.metric("RMSE (Hata Payı)", f"{rmse:.2f}")
            
            # Gerçek vs Tahmin Grafiği
            st.markdown("### 📈 Gerçek vs. Tahmin Edilen Permeabilite Değerleri")
            fig_ap, ax_ap = plt.subplots(figsize=(6, 4))
            sns.scatterplot(x=y_test, y=y_pred, ax=ax_ap, color='purple', s=80, alpha=0.8)
            
            min_val = min(y_test.min(), y_pred.min())
            max_val = max(y_test.max(), y_pred.max())
            ax_ap.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='İdeal Uyum (y=x)')
            
            ax_ap.set_xlabel("Gerçek Log Pe")
            ax_ap.set_ylabel("Tahmin Edilen Log Pe")
            ax_ap.legend()
            st.pyplot(fig_ap)
            
            st.markdown("### 🔬 SHAP Özellik Önem Grafiği (Top 10 Özellik)")
            explainer = shap.Explainer(model)
            shap_values = explainer(X)
            
            fig, ax = plt.subplots(figsize=(8, 4))
            shap.summary_plot(shap_values, X, plot_type="bar", max_display=10, show=False)
            st.pyplot(fig)
        else:
            st.warning("Yeterli veri bulunamadı.")
else:
    st.error("Veri setleri yüklenemedi. Lütfen dosya yollarını kontrol edin.")