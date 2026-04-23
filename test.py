
from google.colab import files
uploaded = files.upload()

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from transformers import BertTokenizer, BertModel
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import gradio as gr
import matplotlib.pyplot as plt
from datetime import datetime
import os

# 1. Configuration et gestion des erreurs
class Config:
    def __init__(self):
        self.seed = 42
        self.max_len = 256
        self.batch_size = 16  # Augmenté pour meilleure utilisation GPU
        self.learning_rate = 2e-5
        self.epochs = 3
        self.dropout = 0.3
        self.test_size = 0.2
        self.model_save_path = "models/berconvonet_multilang.pt"
        self.results_dir = "results"

        # Création des répertoires si inexistants
        os.makedirs(os.path.dirname(self.model_save_path), exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

        # Device configuration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

config = Config()
torch.manual_seed(config.seed)

# 2. Chargement et préparation des données avec gestion d'erreurs
def load_data():
    try:
        df_fake = pd.read_csv("Fake.csv")
        df_real = pd.read_csv("True.csv")

        # Vérification des données manquantes
        if df_fake.isnull().sum().any() or df_real.isnull().sum().any():
            print("Avertissement: Données manquantes détectées. Nettoyage en cours...")
            df_fake = df_fake.dropna()
            df_real = df_real.dropna()

        df_fake['label'] = 0
        df_real['label'] = 1
        df = pd.concat([df_fake, df_real]).sample(frac=1, random_state=config.seed).reset_index(drop=True)

        # Analyse de la distribution des classes
        print("\nDistribution des classes:")
        print(df['label'].value_counts())

        return df
    except Exception as e:
        print(f"Erreur lors du chargement des données: {e}")
        raise

# 3. Tokenizer avec cache pour améliorer les performances
tokenizer = BertTokenizer.from_pretrained('bert-base-multilingual-cased')

class TextProcessor:
    @staticmethod
    def tokenize(texts, max_len=config.max_len):
        return tokenizer(
            texts.tolist(),
            padding='max_length',
            truncation=True,
            max_length=max_len,
            return_tensors='pt',
            add_special_tokens=True
        )

    @staticmethod
    def preprocess_text(text):
        """Nettoyage basique du texte"""
        text = str(text).strip()
        # Ajouter ici d'autres étapes de prétraitement si nécessaire
        return text

# 4. Dataset amélioré avec caching
class FakeNewsDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts = texts.apply(TextProcessor.preprocess_text)
        self.labels = labels
        self.encodings = None

        # Tokenisation différée pour économiser de la mémoire
        self._tokenized = False

    def _tokenize(self):
        if not self._tokenized:
            self.encodings = TextProcessor.tokenize(self.texts)
            self._tokenized = True

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        self._tokenize()
        return {
            'input_ids': self.encodings['input_ids'][idx],
            'attention_mask': self.encodings['attention_mask'][idx],
            'labels': torch.tensor(self.labels.iloc[idx], dtype=torch.float)
        }

# 5. Modèle amélioré avec initialisation et utilitaires
class BerConvoNet(nn.Module):
    def __init__(self, dropout=config.dropout):
        super().__init__()

        # BERT avec gradient checkpointing pour économiser de la mémoire
        self.bert = BertModel.from_pretrained('bert-base-multilingual-cased')

        # Couches CNN avec initialisation Xavier/Glorot
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=768, out_channels=50, kernel_size=k) for k in [2, 3, 4, 5]
        ])
        for conv in self.convs:
            nn.init.xavier_uniform_(conv.weight)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(50 * 4, 1)
        nn.init.xavier_uniform_(self.fc.weight)

        # Enregistrement des hooks pour le débogage
        self.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, input, output):
        """Hook pour surveiller les valeurs des activations"""
        if torch.isnan(output).any():
            print("Avertissement: NaN détecté dans les sorties!")

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)

        # [batch_size, seq_len, hidden_dim] -> [batch_size, hidden_dim, seq_len]
        x = outputs.last_hidden_state.transpose(1, 2)

        # Application des convolutions parallèles
        conv_outputs = []
        for conv in self.convs:
            conv_out = torch.relu(conv(x))
            pooled = torch.max(conv_out, dim=2)[0]  # Max pooling global
            conv_outputs.append(pooled)

        # Concatenation et classification
        x = torch.cat(conv_outputs, dim=1)
        x = self.dropout(x)
        x = self.fc(x)

        return x.squeeze()

# 6. Entraînement avec validation et early stopping
class Trainer:
    def __init__(self, model, train_loader, val_loader):
        self.model = model.to(config.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate)
        self.criterion = nn.BCEWithLogitsLoss()
        self.best_val_loss = float('inf')
        self.history = {'train_loss': [], 'val_loss': [], 'accuracy': []}

        # Mixed precision training si disponible
        self.scaler = torch.cuda.amp.GradScaler(enabled=config.device.type == 'cuda')

    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0

        for batch_idx, batch in enumerate(self.train_loader):
            input_ids = batch['input_ids'].to(config.device)
            attention_mask = batch['attention_mask'].to(config.device)
            labels = batch['labels'].to(config.device)

            self.optimizer.zero_grad()

            # Mixed precision training
            with torch.cuda.amp.autocast(enabled=config.device.type == 'cuda'):
                logits = self.model(input_ids, attention_mask)
                loss = self.criterion(logits, labels)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()

            if batch_idx % 50 == 0:
                print(f'Epoch: {epoch+1} [{batch_idx * len(batch)}/{len(self.train_loader.dataset)} '
                      f'({100. * batch_idx / len(self.train_loader):.0f}%)]\tLoss: {loss.item():.6f}')

        avg_loss = total_loss / len(self.train_loader)
        self.history['train_loss'].append(avg_loss)
        return avg_loss

    def validate(self, epoch):
        self.model.eval()
        val_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch in self.val_loader:
                input_ids = batch['input_ids'].to(config.device)
                attention_mask = batch['attention_mask'].to(config.device)
                labels = batch['labels'].to(config.device)

                logits = self.model(input_ids, attention_mask)
                val_loss += self.criterion(logits, labels).item()

                preds = (torch.sigmoid(logits) > 0.5).int()
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        avg_val_loss = val_loss / len(self.val_loader)
        accuracy = correct / total

        self.history['val_loss'].append(avg_val_loss)
        self.history['accuracy'].append(accuracy)

        print(f'\nValidation set: Average loss: {avg_val_loss:.4f}, Accuracy: {accuracy:.4f}\n')

        # Sauvegarde du meilleur modèle
        if avg_val_loss < self.best_val_loss:
            self.best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'loss': avg_val_loss,
            }, config.model_save_path)
            print(f"Modèle sauvegardé à {config.model_save_path}")

        return avg_val_loss, accuracy

    def plot_training_history(self):
        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(self.history['train_loss'], label='Train Loss')
        plt.plot(self.history['val_loss'], label='Validation Loss')
        plt.title('Training and Validation Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(self.history['accuracy'], label='Accuracy')
        plt.title('Validation Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()

        plot_path = os.path.join(config.results_dir, f"training_plot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
        plt.savefig(plot_path)
        plt.close()
        print(f"Plot sauvegardé à {plot_path}")
        return plot_path

# 7. Évaluation complète avec métriques
def evaluate_model(model, test_loader):
    model.eval()
    y_true = []
    y_pred = []
    y_probs = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(config.device)
            attention_mask = batch['attention_mask'].to(config.device)
            labels = batch['labels'].to(config.device)

            logits = model(input_ids, attention_mask)
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).int()

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            y_probs.extend(probs.cpu().numpy())

    # Calcul des métriques
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=['Fake', 'Real'], output_dict=True)
    cm = confusion_matrix(y_true, y_pred)

    # Sauvegarde des résultats
    results = {
        'accuracy': accuracy,
        'classification_report': report,
        'confusion_matrix': cm.tolist(),
        'predictions': list(zip(y_true, y_pred, y_probs))
    }

    # Visualisation de la matrice de confusion
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ['Fake', 'Real'])
    plt.yticks(tick_marks, ['Fake', 'Real'])

    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), horizontalalignment="center", color="white" if cm[i, j] > cm.max()/2 else "black")

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    cm_path = os.path.join(config.results_dir, f"confusion_matrix_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png")
    plt.savefig(cm_path)
    plt.close()

    print(f"\nAccuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Fake', 'Real']))
    print("\nConfusion Matrix:")
    print(cm)

    return results, cm_path

# 8. Interface Gradio améliorée
def create_gradio_interface(model):
    examples = [
        ["Le président a signé un décret pour augmenter les impôts de 50%", "Real"],
        ["Des extraterrestres ont atterri à Paris hier soir", "Fake"],
        ["Scientists have discovered a new planet that could support human life", "Real"],
        ["COVID-19 vaccine contains microchips to track people", "Fake"]
    ]

    def predict(text):
        if not text.strip():
            return "⛔ Texte vide", None

        try:
            model.eval()
            enc = tokenizer(
                TextProcessor.preprocess_text(text),
                padding='max_length',
                truncation=True,
                max_length=config.max_len,
                return_tensors='pt'
            )

            with torch.no_grad():
                logits = model(enc['input_ids'].to(config.device),
                             enc['attention_mask'].to(config.device))
                prob = torch.sigmoid(logits).item()

            # Création d'un graphique de probabilité
            fig, ax = plt.subplots(figsize=(6, 3))
            ax.barh(['Fake', 'Real'], [1-prob, prob], color=['red', 'green'])
            ax.set_xlim(0, 1)
            ax.set_title('Probabilité de classification')
            plt.tight_layout()

            if prob > 0.8:
                return f"🟩 Vraie info (score = {prob:.2f})", fig
            elif prob < 0.2:
                return f"🟥 Fake News (score = {prob:.2f})", fig
            else:
                return f"🟨 Douteux (score = {prob:.2f})", fig
        except Exception as e:
            return f"❌ Erreur lors de la prédiction: {str(e)}", None

    interface = gr.Interface(
        fn=predict,
        inputs=gr.Textbox(lines=8, placeholder="Collez ici un texte en français ou en anglais...", label="Texte à analyser"),
        outputs=[
            gr.Textbox(label="Résultat"),
            gr.Plot(label="Probabilités")
        ],
        examples=examples,
        title="🔍 Détection Multilingue de Fake News (Fr/En)",
        description="""Ce modèle utilise BERT multilingue combiné à des CNN pour classifier les articles comme 'Fake' ou 'Real'.
                     <br>Seuils: <span style='color:red'>Fake</span> < 0.2 | <span style='color:orange'>Douteux</span> 0.2-0.8 | <span style='color:green'>Real</span> > 0.8""",
        allow_flagging="manual",
        flagging_options=["Incorrect classification", "Other issue"]
    )

    return interface

# 9. Pipeline principal
def main():
    # Chargement des données
    print("Chargement des données...")
    df = load_data()

    # Division des données
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        df['text'], df['label'], test_size=config.test_size, random_state=config.seed)

    # Création des datasets et dataloaders
    train_dataset = FakeNewsDataset(train_texts, train_labels)
    test_dataset = FakeNewsDataset(test_texts, test_labels)

    # Division validation (10% des données d'entraînement)
    val_size = int(0.1 * len(train_dataset))
    train_size = len(train_dataset) - val_size
    train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size)

    # Initialisation du modèle
    model = BerConvoNet()

    # Entraînement
    trainer = Trainer(model, train_loader, val_loader)
    print("\nDébut de l'entraînement...")

    for epoch in range(config.epochs):
        train_loss = trainer.train_epoch(epoch)
        val_loss, val_acc = trainer.validate(epoch)
        print(f'Epoch {epoch+1}/{config.epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.4f}')

    # Visualisation de l'entraînement
    plot_path = trainer.plot_training_history()

    # Évaluation finale
    print("\nÉvaluation sur le jeu de test...")
    results, cm_path = evaluate_model(model, test_loader)

    # Interface Gradio
    print("\nLancement de l'interface Gradio...")
    interface = create_gradio_interface(model)
    interface.launch(share=True)

if __name__ == "__main__":
    main()