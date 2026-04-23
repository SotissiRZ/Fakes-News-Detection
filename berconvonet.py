import torch
import torch.nn as nn
from transformers import BertModel

class BerConvoNet(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=768, out_channels=50, kernel_size=k)
            for k in [2, 3, 4, 5]
        ])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(50 * 4, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_ids, attention_mask):
        with torch.no_grad():
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        x = outputs.last_hidden_state.transpose(1, 2)
        x = [torch.relu(conv(x)) for conv in self.convs]
        x = [torch.max(c, dim=2)[0] for c in x]
        x = torch.cat(x, dim=1)
        x = self.dropout(x)
        x = self.fc(x)
        return self.sigmoid(x).squeeze()
