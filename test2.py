import streamlit as st
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertModel
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# Configuration de Streamlit
st.set_page_config(
    page_title="Détection de Fake News",
    page_icon="🔍",
    layout="wide"
)

# 1. Chargement des modèles avec cache
@st.cache_resource
def load_models():
    try:
        st.info("Chargement des modèles BERT...")
        tokenizer = BertTokenizer.from_pretrained('bert-base-multilingual-cased')
        model = BertModel.from_pretrained('bert-base-multilingual-cased')
        return tokenizer, model
    except Exception as e:
        st.error(f"Erreur de chargement des modèles: {str(e)}")
        return None, None

# 2. Chargement des données
@st.cache_data
def load_data():
    try:
        df_fake = pd.read_csv("data/Fake.csv")
        df_real = pd.read_csv("data/True.csv")
        
        df_fake['label'] = 0
        df_real['label'] = 1
        
        return pd.concat([df_fake, df_real]).sample(frac=1).reset_index(drop=True)
    except Exception as e:
        st.error(f"Erreur de chargement des données: {str(e)}")
        return None

# 3. Modèle simplifié
class FakeNewsDetector(nn.Module):
    def __init__(self, bert_model):
        super().__init__()
        self.bert = bert_model
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1)
        )
    
    def forward(self, input_ids, attention_mask):
        with torch.no_grad():  # Ne pas fine-tuner BERT
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Utiliser seulement le token [CLS] pour la classification
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_embedding).squeeze()

# 4. Interface Streamlit
def main():
    st.title("🔍 Détection de Fake News Multilingue")
    
    # Initialisation
    tokenizer, bert_model = load_models()
    if tokenizer is None or bert_model is None:
        return
    
    df = load_data()
    if df is None:
        return
    
    # Sélection du device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    st.info(f"Utilisation de : {device}")
    
    # Création du modèle
    model = FakeNewsDetector(bert_model).to(device)
    
    # Section d'entraînement
    with st.sidebar:
        st.header("Paramètres d'entraînement")
        epochs = st.slider("Nombre d'époques", 1, 5, 2)
        batch_size = st.selectbox("Taille du batch", [8, 16, 32])
        
        if st.button("Entraîner le modèle"):
            # Préparation des données
            train_texts, test_texts, train_labels, test_labels = train_test_split(
                df['text'], df['label'], test_size=0.2, random_state=42)
            
            # Datasets et DataLoaders simplifiés
            train_encodings = tokenizer(train_texts.tolist(), truncation=True, padding=True, max_length=256)
            test_encodings = tokenizer(test_texts.tolist(), truncation=True, padding=True, max_length=256)
            
            train_dataset = torch.utils.data.TensorDataset(
                torch.tensor(train_encodings['input_ids']),
                torch.tensor(train_encodings['attention_mask']),
                torch.tensor(train_labels.values, dtype=torch.float)
            )
            
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            
            # Entraînement
            optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
            criterion = nn.BCEWithLogitsLoss()
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            model.train()
            for epoch in range(epochs):
                total_loss = 0
                for i, (input_ids, attention_mask, labels) in enumerate(train_loader):
                    input_ids = input_ids.to(device)
                    attention_mask = attention_mask.to(device)
                    labels = labels.to(device)
                    
                    optimizer.zero_grad()
                    outputs = model(input_ids, attention_mask)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    
                    total_loss += loss.item()
                    progress_bar.progress((i + epoch * len(train_loader)) / (epochs * len(train_loader)))
                
                status_text.text(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss/len(train_loader):.4f}")
            
            st.success("Entraînement terminé!")
            st.session_state.model = model
    
    # Section de prédiction
    st.header("Tester un article")
    user_input = st.text_area("Entrez le texte à analyser:", height=200)
    
    if st.button("Analyser"):
        if not user_input.strip():
            st.warning("Veuillez entrer un texte à analyser")
        else:
            if 'model' not in st.session_state:
                st.warning("Veuillez d'abord entraîner le modèle")
                return
            
            with st.spinner("Analyse en cours..."):
                model = st.session_state.model
                model.eval()
                
                encoding = tokenizer(
                    user_input,
                    truncation=True,
                    padding=True,
                    max_length=256,
                    return_tensors='pt'
                )
                
                with torch.no_grad():
                    input_ids = encoding['input_ids'].to(device)
                    attention_mask = encoding['attention_mask'].to(device)
                    output = model(input_ids, attention_mask)
                    prob = torch.sigmoid(output).item()
                
                # Affichage des résultats
                st.subheader("Résultat")
                if prob > 0.7:
                    st.success(f"🟩 Vraie info (confiance: {prob:.2%})")
                elif prob < 0.3:
                    st.error(f"🟥 Fake News (confiance: {1-prob:.2%})")
                else:
                    st.warning(f"🟨 Incertain (score: {prob:.2f})")
                
                # Graphique
                fig, ax = plt.subplots(figsize=(8, 2))
                ax.barh(['Fake News', 'Vraie info'], [1-prob, prob], color=['red', 'green'])
                ax.set_xlim(0, 1)
                st.pyplot(fig)

if __name__ == "__main__":
    main()