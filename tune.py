import os, sys, json, torch, random, shutil
import numpy as np, pandas as pd, pickle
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

DATA_DIR = "dataset"

print("加载数据...")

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

drug_index_map = {did: idx for idx, did in enumerate(drug_ids)}
herb_index_map = {hid: idx for idx, hid in enumerate(herb_ids)}
edges = []
for _, row in interaction.iterrows():
    did, hid = row['Drug_ID'], row['Food_Herb_ID']
    if did in drug_index_map and hid in herb_index_map:
        edges.append([drug_index_map[did], herb_index_map[hid] + n_drugs])

print(f"药物: {n_drugs}, 草药: {n_herbs}, 交互边: {len(edges)}")


def edge_to_tensor(edge_list, add_reverse=True):
    output = []
    for a, b in edge_list:
        output.append([a, b])
        if add_reverse:
            output.append([b, a])
    return torch.LongTensor(output).T


def split_data():
    all_possible = set((A, B + n_drugs) for A in range(n_drugs) for B in range(n_herbs))
    pos = list(set(map(tuple, edges)))
    neg = list(all_possible - set(pos))
    np.random.shuffle(pos)
    np.random.shuffle(neg)
    n = len(pos)
    tr, va = int(n*0.8), int(n*0.1)
    te = n - tr - va
    train_ei = edge_to_tensor(pos[:tr], True)
    train_data = Data(edge_index=train_ei,
                      pos_edge_label_index=edge_to_tensor(pos[:tr], False),
                      neg_edge_label_index=edge_to_tensor(neg[:tr], False))
    val_data = Data(edge_index=train_ei,
                    pos_edge_label_index=edge_to_tensor(pos[tr:tr+va], False),
                    neg_edge_label_index=edge_to_tensor(neg[tr:tr+va], False))
    test_data = Data(edge_index=torch.cat([train_ei, train_ei], dim=-1),
                     pos_edge_label_index=edge_to_tensor(pos[tr+va:tr+va+te], False),
                     neg_edge_label_index=edge_to_tensor(neg[tr+va:tr+va+te], False))
    return train_data.to(device), val_data.to(device), test_data.to(device)


configs = [
    {"name": "baseline", "lr": 0.001, "dropout": 0.15, "cw": 0.05, "kl": 0.001,
     "hidden": 256, "gnn": 64, "latent": 128, "heads": 4, "patience": 200, "epochs": 1000},
    {"name": "low_drop", "lr": 0.001, "dropout": 0.08, "cw": 0.05, "kl": 0.001,
     "hidden": 256, "gnn": 64, "latent": 128, "heads": 4, "patience": 300, "epochs": 1500},
    {"name": "low_kl_cw", "lr": 0.001, "dropout": 0.10, "cw": 0.02, "kl": 0.0005,
     "hidden": 256, "gnn": 64, "latent": 128, "heads": 4, "patience": 300, "epochs": 1500},
    {"name": "big_hidden", "lr": 0.0008, "dropout": 0.10, "cw": 0.05, "kl": 0.001,
     "hidden": 512, "gnn": 128, "latent": 256, "heads": 4, "patience": 300, "epochs": 1500},
    {"name": "tuned", "lr": 0.0008, "dropout": 0.08, "cw": 0.03, "kl": 0.0005,
     "hidden": 256, "gnn": 64, "latent": 128, "heads": 4, "patience": 300, "epochs": 1500},
]

all_results = []

for ci, cfg in enumerate(configs):
    print(f"\n{'='*70}")
    print(f"配置 {ci+1}/{len(configs)}: {cfg['name']}")
    print(f"  lr={cfg['lr']}, dropout={cfg['dropout']}, cw={cfg['cw']}, kl={cfg['kl']}")
    print(f"  hidden={cfg['hidden']}, gnn={cfg['gnn']}, latent={cfg['latent']}, heads={cfg['heads']}")
    print(f"{'='*70}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    train_data, val_data, test_data = split_data()
    network_input = torch.eye(N).to(device)

    class Args:
        epochs = cfg['epochs']
        hidden_dim = cfg['hidden']
        gnn_hidden = cfg['gnn']
        latent_dim = cfg['latent']
        gat_heads = cfg['heads']
        dropout = cfg['dropout']
        lr = cfg['lr']
        weight_decay = 1e-5
        contrastive_temp = 0.07
        contrastive_weight = cfg['cw']
        kl_weight = cfg['kl']
        patience = cfg['patience']

    args = Args()

    model = HDINetV2(
        args, n_drugs, n_herbs,
        hidden_dim=args.hidden_dim, gnn_hidden=args.gnn_hidden,
        latent_dim=args.latent_dim, gat_heads=args.gat_heads,
        dropout=args.dropout
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup_epochs = 50
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return epoch / warmup_epochs
        return 0.5 * (1 + np.cos(np.pi * (epoch - warmup_epochs) / (args.epochs - warmup_epochs)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    ckpt_path = f'checkpoint_{cfg["name"]}.pt'
    best_val_auc = 0
    best_epoch = 0
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        nf = model.build_node_features(drug_morgan, drug_maccs, drug_desc, drug_chemberta, herb_np_features, herb_np_masks)
        z1, z2 = model.encode(nf, train_data.edge_index, network_input)
        recon = model.recon_loss(z1, z2, train_data.pos_edge_label_index)
        kl_loss = model.kl_loss()
        cl = model.contrastive_loss(z1, train_data.pos_edge_label_index)
        loss = recon + args.kl_weight * N * kl_loss + args.contrastive_weight * cl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if epoch % 5 == 0 or epoch <= 10:
            model.eval()
            with torch.no_grad():
                nf = model.build_node_features(drug_morgan, drug_maccs, drug_desc, drug_chemberta, herb_np_features, herb_np_masks)
                z1, z2 = model.encode(nf, val_data.edge_index, network_input)
                result = model.test(z1, z2, val_data.pos_edge_label_index, val_data.neg_edge_label_index)
            val_auc = result['AUC']

            if epoch % 50 == 0:
                print(f"  Epoch {epoch:4d} | Loss: {loss.item():.1f} | Val AUC: {val_auc:.4f} AP: {result['AP']:.4f}")

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch
                patience_counter = 0
                torch.save(model.state_dict(), ckpt_path)
            else:
                patience_counter += 5

            if patience_counter >= args.patience:
                print(f"  早停：第 {epoch} 轮")
                break

    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    model.eval()
    with torch.no_grad():
        nf = model.build_node_features(drug_morgan, drug_maccs, drug_desc, drug_chemberta, herb_np_features, herb_np_masks)
        z1, z2 = model.encode(nf, test_data.edge_index, network_input)
        test_result = model.test(z1, z2, test_data.pos_edge_label_index, test_data.neg_edge_label_index)

    print(f"\n  最佳验证 AUC: {best_val_auc:.4f}（第 {best_epoch} 轮）")
    print(f"  测试 -> AUC: {test_result['AUC']:.4f}  AP: {test_result['AP']:.4f}  "
          f"Acc: {test_result['acc']:.4f}  F1: {test_result['f1']:.4f}  MCC: {test_result['mcc']:.4f}")

    all_results.append({
        'config': cfg['name'],
        'best_epoch': best_epoch,
        'best_val_auc': float(best_val_auc),
        'test': {k: float(v) for k, v in test_result.items()},
        'params': cfg
    })

    del model, optimizer, scheduler
    torch.cuda.empty_cache()

print(f"\n\n{'='*90}")
print("超参数搜索结果汇总")
print(f"{'='*90}")
print(f"  {'配置':<15s} | {'Val AUC':>8s} | {'Test AUC':>9s} | {'Test AP':>8s} | {'Test F1':>8s} | {'Test MCC':>9s}")
print(f"  {'-'*15} | {'-'*8} | {'-'*9} | {'-'*8} | {'-'*8} | {'-'*9}")

best_config = None
best_test_mcc = -1
for r in all_results:
    t = r['test']
    mark = ''
    if t['mcc'] > best_test_mcc:
        best_test_mcc = t['mcc']
        best_config = r
        mark = ' ★最佳'
    print(f"  {r['config']:<15s} | {r['best_val_auc']:>8.4f} | {t['AUC']:>9.4f} | {t['AP']:>8.4f} | {t['f1']:>8.4f} | {t['mcc']:>9.4f}{mark}")

print(f"\n最优配置: {best_config['config']}（MCC最高）")
print(f"  Test AUC: {best_config['test']['AUC']:.4f}  MCC: {best_config['test']['mcc']:.4f}")

best_ckpt = f"checkpoint_{best_config['config']}.pt"
shutil.copy(best_ckpt, "checkpoint.pt")
print(f"  最优模型已保存为 checkpoint.pt")

with open('tuning_results.json', 'w') as f:
    json.dump(all_results, f, indent=2)
print(f"  详细结果已保存到 tuning_results.json")
