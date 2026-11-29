import os
import json
import torch
import random
import numpy as np
import pandas as pd
import pickle
from torch_geometric.data import Data
from model import HDINetV2

seed = 2025
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device('cuda')

# ==================== Hyperparameters ====================
class Args:
    epochs = 1000
    hidden_dim = 256
    gnn_hidden = 64
    latent_dim = 128
    gat_heads = 4
    dropout = 0.15
    lr = 0.001
    weight_decay = 1e-5
    contrastive_temp = 0.07
    contrastive_weight = 0.05
    kl_weight = 0.001
    patience = 200

args = Args()

# ==================== Load Preprocessed Features ====================
DATA_DIR = "dataset"
CHECKPOINT = "checkpoint.pt"

print("=" * 70)
print("HDI-Net v2: DDID Clean Dataset Experiment")
print("=" * 70)

drug_morgan = torch.tensor(np.load(f"{DATA_DIR}/drug_morgan.npy"), dtype=torch.float).to(device)
drug_maccs = torch.tensor(np.load(f"{DATA_DIR}/drug_maccs.npy"), dtype=torch.float).to(device)
drug_desc = torch.tensor(np.load(f"{DATA_DIR}/drug_descriptors.npy"), dtype=torch.float).to(device)
drug_chemberta = torch.tensor(np.load(f"{DATA_DIR}/drug_chemberta.npy"), dtype=torch.float).to(device)

herb_np_features = torch.tensor(np.load(f"{DATA_DIR}/herb_np_features.npy"), dtype=torch.float).to(device)
herb_np_masks = torch.tensor(np.load(f"{DATA_DIR}/herb_np_masks.npy"), dtype=torch.float).to(device)

with open(f"{DATA_DIR}/drug_ids.pkl", "rb") as f:
    drug_ids = pickle.load(f)
with open(f"{DATA_DIR}/herb_ids.pkl", "rb") as f:
    herb_ids = pickle.load(f)

interaction = pd.read_csv(f"{DATA_DIR}/DHI.csv")

n_drugs = len(drug_ids)
n_herbs = len(herb_ids)
N = n_drugs + n_herbs

print(f"  Drugs: {n_drugs}, Herbs: {n_herbs}, Total nodes: {N}")
print(f"  Drug Morgan: {drug_morgan.shape}")
print(f"  Drug MACCS: {drug_maccs.shape}")
print(f"  Drug Descriptors: {drug_desc.shape}")
print(f"  Drug ChemBERTa: {drug_chemberta.shape}")
print(f"  Herb NP features: {herb_np_features.shape}")
print(f"  Herb NP masks: {herb_np_masks.shape}")

# ==================== Build Graph ====================
drug_index_map = {drug_id: idx for idx, drug_id in enumerate(drug_ids)}
herb_index_map = {herb_id: idx for idx, herb_id in enumerate(herb_ids)}

edges = []
for _, row in interaction.iterrows():
    drug_id = row['Drug_ID']
    herb_id = row['Food_Herb_ID']
    if drug_id in drug_index_map and herb_id in herb_index_map:
        drug_idx = drug_index_map[drug_id]
        herb_idx = herb_index_map[herb_id] + n_drugs
        edges.append([drug_idx, herb_idx])

print(f"  Interactions (edges): {len(edges)}")


def edge_to_tensor(edge_list, add_reverse=True):
    output = []
    for edge in edge_list:
        a, b = edge
        output.append([a, b])
        if add_reverse:
            output.append([b, a])
    return torch.LongTensor(output).T


def split_data(ratio=1, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    all_possible_edges = set(
        (A, B + n_drugs) for A in range(n_drugs) for B in range(n_herbs)
    )
    positive_edges = set(map(tuple, edges))
    negative_edges = list(all_possible_edges - positive_edges)
    positive_edges = list(positive_edges)
    np.random.shuffle(positive_edges)
    np.random.shuffle(negative_edges)

    num_edge = len(positive_edges)
    train_num = int(num_edge * train_ratio)
    val_num = int(num_edge * val_ratio)
    test_num = int(num_edge * test_ratio)

    train_pos = positive_edges[:train_num]
    train_neg = negative_edges[:train_num * ratio]
    val_pos = positive_edges[train_num:train_num + val_num]
    val_neg = negative_edges[train_num * ratio:(train_num + val_num) * ratio]
    test_pos = positive_edges[train_num + val_num:train_num + val_num + test_num]
    test_neg = negative_edges[(train_num + val_num) * ratio:(train_num + val_num + test_num) * ratio]

    train_edge_index = edge_to_tensor(train_pos, add_reverse=True)

    train_data = Data(
        edge_index=train_edge_index,
        pos_edge_label_index=edge_to_tensor(train_pos, add_reverse=False),
        neg_edge_label_index=edge_to_tensor(train_neg, add_reverse=False)
    )
    val_data = Data(
        edge_index=train_edge_index,
        pos_edge_label_index=edge_to_tensor(val_pos, add_reverse=False),
        neg_edge_label_index=edge_to_tensor(val_neg, add_reverse=False)
    )
    test_data = Data(
        edge_index=torch.cat([train_edge_index, train_edge_index], dim=-1),
        pos_edge_label_index=edge_to_tensor(test_pos, add_reverse=False),
        neg_edge_label_index=edge_to_tensor(test_neg, add_reverse=False)
    )
    return train_data, val_data, test_data


print("\nSplitting data...")
train_data, val_data, test_data = split_data()
train_data = train_data.to(device)
val_data = val_data.to(device)
test_data = test_data.to(device)

print(f"  Train pos edges: {train_data.pos_edge_label_index.size(1)}")
print(f"  Val pos edges: {val_data.pos_edge_label_index.size(1)}")
print(f"  Test pos edges: {test_data.pos_edge_label_index.size(1)}")

# ==================== Model ====================
print("\nInitializing model...")
model = HDINetV2(
    args, n_drugs, n_herbs,
    hidden_dim=args.hidden_dim,
    gnn_hidden=args.gnn_hidden,
    latent_dim=args.latent_dim,
    gat_heads=args.gat_heads,
    dropout=args.dropout
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

# Warmup + Cosine Annealing
warmup_epochs = 50
def lr_lambda(epoch):
    if epoch < warmup_epochs:
        return epoch / warmup_epochs
    return 0.5 * (1 + np.cos(np.pi * (epoch - warmup_epochs) / (args.epochs - warmup_epochs)))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

network_input = torch.eye(N).to(device)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  Total parameters: {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")


# ==================== Training ====================
def train(epoch):
    model.train()
    optimizer.zero_grad()

    node_features = model.build_node_features(
        drug_morgan, drug_maccs, drug_desc, drug_chemberta,
        herb_np_features, herb_np_masks
    )

    z1, z2 = model.encode(node_features, train_data.edge_index, network_input)

    recon = model.recon_loss(z1, z2, train_data.pos_edge_label_index)
    kl = model.kl_loss()
    cl = model.contrastive_loss(z1, train_data.pos_edge_label_index)

    loss = recon + args.kl_weight * N * kl + args.contrastive_weight * cl

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()

    return loss.item(), recon.item(), kl.item(), cl.item()


def evaluate(data):
    model.eval()
    with torch.no_grad():
        node_features = model.build_node_features(
            drug_morgan, drug_maccs, drug_desc, drug_chemberta,
            herb_np_features, herb_np_masks
        )
        z1, z2 = model.encode(node_features, data.edge_index, network_input)
        result = model.test(z1, z2, data.pos_edge_label_index, data.neg_edge_label_index)
    return result


# ==================== Training Loop ====================
best_val_auc = 0
best_epoch = 0

print(f"\n{'=' * 70}")
print(f"Starting training for {args.epochs} epochs (no early stopping)...")
print(f"{'=' * 70}")

for epoch in range(1, args.epochs + 1):
    loss, recon, kl, cl = train(epoch)

    if epoch % 5 == 0 or epoch <= 10:
        result = evaluate(val_data)
        val_auc = result['AUC']

        lr_now = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch:4d} | Loss: {loss:10.2f} (recon={recon:.2f}, kl={kl:.4f}, cl={cl:.2f}) | "
              f"LR: {lr_now:.6f} | "
              f"Val AUC: {val_auc:.4f} AP: {result['AP']:.4f} "
              f"F1: {result['f1']:.4f} MCC: {result['mcc']:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            torch.save(model.state_dict(), CHECKPOINT)
            print(f"  >> New best model saved! AUC: {val_auc:.4f}")

# ==================== Testing ====================
print(f"\n{'=' * 70}")
print(f"Best validation AUC: {best_val_auc:.4f} at epoch {best_epoch}")
print("Loading best model for testing...")
model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))

test_result = evaluate(test_data)

print(f"\n{'=' * 70}")
print("FINAL TEST RESULTS (HDI-Net v2 on DDID Clean)")
print(f"{'=' * 70}")
for k, v in test_result.items():
    print(f"  {k:>4s}: {v:.4f}")
print(f"{'=' * 70}")

# ==================== Save Results ====================
results = {
    'dataset': 'DDID_clean',
    'best_epoch': best_epoch,
    'best_val_auc': float(best_val_auc),
    'test_results': {k: float(v) for k, v in test_result.items()},
    'args': {k: v for k, v in vars(args).items() if not k.startswith('_')}
}
with open('results.json', 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to results.json")
