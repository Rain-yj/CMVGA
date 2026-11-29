"""
HDI-Net v2: Improved Model Architecture
1: Multi-Modal Attention-Gated Drug Feature Fusion
2: Component-Level Attention Aggregation for Herb Features
3: GATv2-Based Variational Graph Encoder with Contrastive Learning
"""

import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric.nn.inits import reset
from torch_geometric.utils import add_self_loops, negative_sampling, remove_self_loops
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-15
MAX_LOGSTD = 10


def calculate_metrics(y_true, y_pred):
    TP = sum((y_true[i] == 1 and y_pred[i] == 1) for i in range(len(y_true)))
    TN = sum((y_true[i] == 0 and y_pred[i] == 0) for i in range(len(y_true)))
    FP = sum((y_true[i] == 0 and y_pred[i] == 1) for i in range(len(y_true)))
    FN = sum((y_true[i] == 1 and y_pred[i] == 0) for i in range(len(y_true)))
    accuracy = (TP + TN) / (TP + TN + FP + FN + 1e-10)
    sensitivity = TP / (TP + FN + 1e-10)
    precision = TP / (TP + FP + 1e-10)
    specificity = TN / (TN + FP + 1e-10)
    mcc_denom = np.sqrt(float((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)))
    mcc = (TP * TN - FP * FN) / (mcc_denom + 1e-10)
    F1_score = 2 * (precision * sensitivity) / (precision + sensitivity + 1e-10)
    return accuracy, sensitivity, precision, specificity, F1_score, mcc


# ==================== Innovation 1: Multi-Modal Drug Feature Fusion ====================
class MultiModalDrugFusion(nn.Module):
    def __init__(self, morgan_dim=2048, maccs_dim=167, desc_dim=10, chemberta_dim=768,
                 hidden_dim=256, n_heads=4, dropout=0.1):
        super().__init__()
        self.n_modals = 4
        self.hidden_dim = hidden_dim

        self.proj_morgan = nn.Sequential(
            nn.Linear(morgan_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj_maccs = nn.Sequential(
            nn.Linear(maccs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj_desc = nn.Sequential(
            nn.Linear(desc_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj_chemberta = nn.Sequential(
            nn.Linear(chemberta_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=n_heads, dropout=dropout, batch_first=True
        )

        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * self.n_modals, self.n_modals),
            nn.Softmax(dim=-1)
        )
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, morgan, maccs, desc, chemberta):
        h_morgan = self.proj_morgan(morgan)          # (N, hidden)
        h_maccs = self.proj_maccs(maccs)             # (N, hidden)
        h_desc = self.proj_desc(desc)                # (N, hidden)
        h_chemberta = self.proj_chemberta(chemberta) # (N, hidden)

        modal_stack = torch.stack([h_morgan, h_maccs, h_desc, h_chemberta], dim=1)  # (N, 4, hidden)
        attn_out, _ = self.attention(modal_stack, modal_stack, modal_stack)  # (N, 4, hidden)

        gate_input = torch.cat([h_morgan, h_maccs, h_desc, h_chemberta], dim=-1)  # (N, 4*hidden)
        gate_weights = self.gate(gate_input)  # (N, 4)

        fused = (attn_out * gate_weights.unsqueeze(-1)).sum(dim=1)  # (N, hidden)
        fused = self.output_norm(fused)
        return fused


# ==================== Innovation 2: Component-Level Herb Feature Aggregation ====================
class ComponentHerbAggregator(nn.Module):
    def __init__(self, np_feat_dim=2048, hidden_dim=256, n_heads=4, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.np_proj = nn.Sequential(
            nn.Linear(np_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.self_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=n_heads, dropout=dropout, batch_first=True
        )

        self.importance_score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.Tanh(),
            nn.Linear(hidden_dim // 4, 1)
        )

        self.output_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, np_features, np_masks):
        """
        np_features: (N_herb, max_np, np_feat_dim)
        np_masks: (N_herb, max_np) - 1 for valid NP, 0 for padding
        """
        batch_size = 64
        n_herbs = np_features.size(0)
        all_outputs = []

        for start in range(0, n_herbs, batch_size):
            end = min(start + batch_size, n_herbs)
            batch_features = np_features[start:end]
            batch_masks = np_masks[start:end]

            h = self.np_proj(batch_features)  # (batch, max_np, hidden)

            key_padding_mask = (batch_masks == 0)  # True = ignore
            attn_out, _ = self.self_attention(
                h, h, h, key_padding_mask=key_padding_mask
            )  # (batch, max_np, hidden)

            scores = self.importance_score(attn_out).squeeze(-1)  # (batch, max_np)
            scores = scores.masked_fill(batch_masks == 0, float('-inf'))
            weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (batch, max_np, 1)

            aggregated = (attn_out * weights).sum(dim=1)  # (batch, hidden)
            output = self.output_mlp(aggregated)
            all_outputs.append(output)

        return torch.cat(all_outputs, dim=0)


# ==================== Innovation 3: GATv2-Based Variational Encoder ====================
class GATv2Encoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, heads=4, dropout=0.1):
        super().__init__()
        self.conv1 = GATv2Conv(in_channels, hidden_channels, heads=heads, dropout=dropout, concat=True)
        self.bn1 = nn.BatchNorm1d(hidden_channels * heads)

        self.conv2_mu = GATv2Conv(hidden_channels * heads, out_channels, heads=1, dropout=dropout, concat=False)
        self.conv2_logstd = GATv2Conv(hidden_channels * heads, out_channels, heads=1, dropout=dropout, concat=False)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.elu(x)
        x = self.dropout(x)

        mu = self.conv2_mu(x, edge_index)
        logstd = self.conv2_logstd(x, edge_index).clamp(max=MAX_LOGSTD)
        return mu, logstd


# ==================== Improved MLP Decoder ====================
class MLPDecoder(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, dropout=0.1):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, 1)
        )

    def forward(self, z, edge_index):
        h_src = z[edge_index[0]]
        h_dst = z[edge_index[1]]
        inner = (h_src * h_dst).sum(dim=1)
        mlp_score = self.edge_mlp(h_src * h_dst).squeeze(-1)
        return torch.sigmoid(inner + mlp_score)


# ==================== Network-View Encoder (from original, preserved) ====================
class NetworkEncoder(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.linear_mu = nn.Linear(in_channels, out_channels, bias=False)
        self.linear_logstd = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x, edge_index):
        mu = self.linear_mu(x)
        mu = F.normalize(mu, p=2, dim=1) * 0.8
        logstd = self.linear_logstd(x)
        return mu, logstd


# ==================== Full Model: HDI-Net v2 ====================
class HDINetV2(nn.Module):
    def __init__(self, args, n_drugs, n_herbs,
                 morgan_dim=2048, maccs_dim=167, desc_dim=10, chemberta_dim=768,
                 np_feat_dim=2048, hidden_dim=256, gnn_hidden=64, latent_dim=128,
                 gat_heads=4, dropout=0.1):
        super().__init__()

        self.n_drugs = n_drugs
        self.n_herbs = n_herbs
        N = n_drugs + n_herbs

        # Innovation 1: Multi-Modal Drug Fusion
        self.drug_fusion = MultiModalDrugFusion(
            morgan_dim, maccs_dim, desc_dim, chemberta_dim,
            hidden_dim, n_heads=4, dropout=dropout
        )

        # Innovation 2: Component-Level Herb Aggregation
        self.herb_aggregator = ComponentHerbAggregator(
            np_feat_dim, hidden_dim, n_heads=4, dropout=dropout
        )

        # Innovation 3: GATv2 Encoder (Feature View)
        self.feature_encoder = GATv2Encoder(
            hidden_dim, gnn_hidden, latent_dim, heads=gat_heads, dropout=dropout
        )

        # Network View Encoder (preserved from original)
        self.network_encoder = NetworkEncoder(N, 2)

        # Improved MLP Decoder
        self.decoder = MLPDecoder(latent_dim, hidden_channels=64, dropout=dropout)

        # Contrastive Learning Projection Head
        self.contrastive_proj = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim // 2)
        )

        self.contrastive_temp = getattr(args, 'contrastive_temp', 0.07)

    def build_node_features(self, drug_morgan, drug_maccs, drug_desc, drug_chemberta,
                            herb_np_features, herb_np_masks):
        drug_feat = self.drug_fusion(drug_morgan, drug_maccs, drug_desc, drug_chemberta)
        herb_feat = self.herb_aggregator(herb_np_features, herb_np_masks)
        node_features = torch.cat([drug_feat, herb_feat], dim=0)
        return node_features

    def reparametrize(self, mu, logstd):
        if self.training:
            return mu + torch.randn_like(logstd) * torch.exp(logstd)
        return mu

    def encode(self, node_features, edge_index, network_input):
        # Feature View (GATv2)
        mu1, logstd1 = self.feature_encoder(node_features, edge_index)
        self.__mu1__, self.__logstd1__ = mu1, logstd1
        z1 = self.reparametrize(mu1, logstd1)

        # Network View
        mu2, logstd2 = self.network_encoder(network_input, edge_index)
        self.__mu2__, self.__logstd2__ = mu2, logstd2.clamp(max=MAX_LOGSTD)
        z2 = self.reparametrize(mu2, logstd2)

        return z1, z2

    def decode(self, z1, z2, edge_index):
        feat_pred = self.decoder(z1, edge_index)
        net_pred = torch.sigmoid(z2[edge_index[0], 0] + z2[edge_index[1], 0])
        alpha = torch.sigmoid((z1[edge_index[0]] * z1[edge_index[1]]).sum(dim=1))
        return alpha * feat_pred + (1 - alpha) * net_pred

    def recon_loss(self, z1, z2, pos_edge_index, neg_edge_index=None):
        pos_pred = self.decode(z1, z2, pos_edge_index)
        pos_loss = -torch.log(pos_pred + EPS).sum()

        if neg_edge_index is None:
            pos_ei, _ = remove_self_loops(pos_edge_index)
            pos_ei, _ = add_self_loops(pos_ei)
            neg_edge_index = negative_sampling(pos_ei, z1.size(0))

        neg_pred = self.decode(z1, z2, neg_edge_index)
        neg_loss = -torch.log(1 - neg_pred + EPS).sum()

        return pos_loss + neg_loss

    def contrastive_loss(self, z1, pos_edge_index):
        z_proj = F.normalize(self.contrastive_proj(z1), dim=-1)
        src = z_proj[pos_edge_index[0]]
        dst = z_proj[pos_edge_index[1]]

        pos_sim = (src * dst).sum(dim=-1) / self.contrastive_temp

        batch_size = min(512, src.size(0))
        indices = torch.randperm(src.size(0), device=src.device)[:batch_size]
        src_batch = src[indices]

        all_sim = torch.mm(src_batch, z_proj.t()) / self.contrastive_temp

        pos_sim_batch = pos_sim[indices]
        log_sum_exp = torch.logsumexp(all_sim, dim=-1)
        loss = (-pos_sim_batch + log_sum_exp).mean()
        return loss

    def kl_loss(self):
        kl1 = -0.5 * torch.mean(
            torch.sum(1 + 2 * self.__logstd1__ - self.__mu1__ ** 2 - self.__logstd1__.exp() ** 2, dim=1)
        )
        kl2 = -0.5 * torch.mean(
            torch.sum(1 + 2 * self.__logstd2__ - self.__mu2__ ** 2 - self.__logstd2__.exp() ** 2, dim=1)
        )
        return kl1 + kl2

    def test(self, z1, z2, pos_edge_index, neg_edge_index):
        pos_y = z1.new_ones(pos_edge_index.size(1))
        neg_y = z1.new_zeros(neg_edge_index.size(1))
        y = torch.cat([pos_y, neg_y], dim=0)

        pos_pred = self.decode(z1, z2, pos_edge_index)
        neg_pred = self.decode(z1, z2, neg_edge_index)
        pred = torch.cat([pos_pred, neg_pred], dim=0)

        y, pred = y.detach().cpu().numpy(), pred.detach().cpu().numpy()

        AUC = roc_auc_score(y, pred)
        AP = average_precision_score(y, pred)

        temp = torch.tensor(pred)
        temp[temp >= 0.5] = 1
        temp[temp < 0.5] = 0
        accuracy, sensitivity, precision, specificity, F1_score, mcc = calculate_metrics(y, temp.cpu())

        return {
            'AUC': AUC, 'AP': AP, 'acc': accuracy, 'sen': sensitivity,
            'pre': precision, 'spe': specificity, 'f1': F1_score, 'mcc': mcc
        }
