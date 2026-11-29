import argparse
import json
import os
import pickle
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from metrics_summary import DEFAULT_SEEDS, aggregate_runs
from model import HDINetV2


@dataclass
class Args:
    epochs: int = 1000
    hidden_dim: int = 256
    gnn_hidden: int = 64
    latent_dim: int = 128
    gat_heads: int = 4
    dropout: float = 0.15
    lr: float = 0.001
    weight_decay: float = 1e-5
    contrastive_temp: float = 0.07
    contrastive_weight: float = 0.05
    kl_weight: float = 0.001


@dataclass
class Dataset:
    features: tuple
    n_drugs: int
    n_herbs: int
    edges: list


def load_dataset(data_dir, device):
    data_dir = Path(data_dir)
    features = tuple(
        torch.as_tensor(np.load(data_dir / filename), dtype=torch.float32, device=device)
        for filename in (
            'drug_morgan.npy', 'drug_maccs.npy', 'drug_descriptors.npy',
            'drug_chemberta.npy', 'herb_np_features.npy', 'herb_np_masks.npy',
        )
    )
    with (data_dir / 'drug_ids.pkl').open('rb') as f:
        drug_ids = pickle.load(f)
    with (data_dir / 'herb_ids.pkl').open('rb') as f:
        herb_ids = pickle.load(f)
    drug_index = {key: i for i, key in enumerate(drug_ids)}
    herb_index = {key: i + len(drug_ids) for i, key in enumerate(herb_ids)}
    interactions = pd.read_csv(data_dir / 'DHI.csv')
    edges = [
        (drug_index[drug_id], herb_index[herb_id])
        for drug_id, herb_id in interactions[['Drug_ID', 'Food_Herb_ID']].itertuples(index=False, name=None)
        if drug_id in drug_index and herb_id in herb_index
    ]
    print(f'Drugs: {len(drug_ids)}, herbs: {len(herb_ids)}, interaction records: {len(edges)}')
    return Dataset(features, len(drug_ids), len(herb_ids), edges)


def edge_to_tensor(edge_list, add_reverse=True):
    output = []
    for a, b in edge_list:
        output.append([a, b])
        if add_reverse:
            output.append([b, a])
    return torch.tensor(output, dtype=torch.long).reshape(-1, 2).T


def split_data(dataset, rng, ratio=1, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    all_possible_edges = set(
        (a, b + dataset.n_drugs) for a in range(dataset.n_drugs) for b in range(dataset.n_herbs)
    )
    positive_edges = set(dataset.edges)
    negative_edges = list(all_possible_edges - positive_edges)
    positive_edges = list(positive_edges)
    rng.shuffle(positive_edges)
    rng.shuffle(negative_edges)

    num_edge = len(positive_edges)
    train_num = int(num_edge * train_ratio)
    val_num = int(num_edge * val_ratio)
    test_num = int(num_edge * test_ratio)
    if min(train_num, val_num, test_num) < 1:
        raise ValueError('The dataset needs a nonempty train, validation and test split.')
    if len(negative_edges) < (train_num + val_num + test_num) * ratio:
        raise ValueError('Not enough unobserved herb-drug pairs for the requested negative ratio.')

    train_pos = positive_edges[:train_num]
    train_neg = negative_edges[:train_num * ratio]
    val_pos = positive_edges[train_num:train_num + val_num]
    val_neg = negative_edges[train_num * ratio:(train_num + val_num) * ratio]
    test_pos = positive_edges[train_num + val_num:train_num + val_num + test_num]
    test_neg = negative_edges[(train_num + val_num) * ratio:(train_num + val_num + test_num) * ratio]
    train_edge_index = edge_to_tensor(train_pos)
    train_data = Data(
        edge_index=train_edge_index,
        pos_edge_label_index=edge_to_tensor(train_pos, False),
        neg_edge_label_index=edge_to_tensor(train_neg, False),
    )
    val_data = Data(
        edge_index=train_edge_index,
        pos_edge_label_index=edge_to_tensor(val_pos, False),
        neg_edge_label_index=edge_to_tensor(val_neg, False),
    )
    test_data = Data(
        edge_index=torch.cat([train_edge_index, train_edge_index], dim=-1),
        pos_edge_label_index=edge_to_tensor(test_pos, False),
        neg_edge_label_index=edge_to_tensor(test_neg, False),
    )
    return train_data, val_data, test_data


@torch.no_grad()
def evaluate(model, dataset, graph, network_input):
    model.eval()
    features = model.build_node_features(*dataset.features)
    z1, z2 = model.encode(features, graph.edge_index, network_input)
    return model.test(z1, z2, graph.pos_edge_label_index, graph.neg_edge_label_index)


def write_results(path, results):
    tmp = NamedTemporaryFile(mode='w', dir=path.parent, delete=False, encoding='utf-8')
    try:
        with tmp:
            json.dump(results, tmp, indent=2, allow_nan=False)
            tmp.write('\n')
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def train_one_seed(seed, args, dataset, device, run_dir):
    """Train a fresh model and test the checkpoint selected on this seed's validation split."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device(device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    train_data, val_data, test_data = [
        graph.to(device) for graph in split_data(dataset, np.random)
    ]
    n_nodes = dataset.n_drugs + dataset.n_herbs
    network_input = torch.eye(n_nodes, device=device)
    model = HDINetV2(
        args, dataset.n_drugs, dataset.n_herbs, hidden_dim=args.hidden_dim,
        gnn_hidden=args.gnn_hidden, latent_dim=args.latent_dim, gat_heads=args.gat_heads,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(epoch):
        warmup_epochs = 50
        if epoch < warmup_epochs:
            return epoch / warmup_epochs
        return 0.5 * (1 + np.cos(np.pi * (epoch - warmup_epochs) / max(1, args.epochs - warmup_epochs)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    best_val_auc = -float('inf')
    best_epoch = None
    checkpoint = run_dir / 'checkpoint.pt'
    print(f'Seed {seed}: train {args.epochs} epochs, save best validation AUC to {checkpoint}')
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        features = model.build_node_features(*dataset.features)
        z1, z2 = model.encode(features, train_data.edge_index, network_input)
        recon = model.recon_loss(z1, z2, train_data.pos_edge_label_index)
        kl = model.kl_loss()
        cl = model.contrastive_loss(z1, train_data.pos_edge_label_index)
        loss = recon + args.kl_weight * n_nodes * kl + args.contrastive_weight * cl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        if epoch <= 10 or epoch % 5 == 0:
            validation = evaluate(model, dataset, val_data, network_input)
            val_auc = float(validation['AUC'])
            print(f'Seed {seed} | epoch {epoch} | loss {loss.item():.3f} | val AUC {val_auc:.4f}')
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_epoch = epoch
                temp_checkpoint = checkpoint.with_suffix('.tmp')
                torch.save(model.state_dict(), temp_checkpoint)
                temp_checkpoint.replace(checkpoint)

    if best_epoch is None:
        raise ValueError(f'Seed {seed} did not produce a valid validation checkpoint.')
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    metrics = evaluate(model, dataset, test_data, network_input)
    run = {
        'seed': seed,
        'best_epoch': best_epoch,
        'best_val_auc': best_val_auc,
        'test_results': {metric: float(value) for metric, value in metrics.items()},
    }
    write_results(run_dir / 'results.json', run)
    print(f'Seed {seed} | best epoch {best_epoch} | test metrics: {run["test_results"]}')
    return run


def main():
    parser = argparse.ArgumentParser(description='Train and evaluate CMVGA across independent random seeds.')
    parser.add_argument('--seeds', type=int, nargs='+', default=DEFAULT_SEEDS,
                        help='Distinct seeds (default: 2025 2026 2027).')
    parser.add_argument('--data-dir', type=Path, default=Path('dataset'))
    parser.add_argument('--output-dir', type=Path, default=Path('.'))
    parser.add_argument('--epochs', type=int, default=Args.epochs)
    parser.add_argument('--device', default='cuda', help='PyTorch device (default: cuda).')
    options = parser.parse_args()
    if len(set(options.seeds)) != len(options.seeds):
        parser.error('--seeds must be distinct.')
    if any(not 0 <= seed < 2**32 for seed in options.seeds):
        parser.error('--seeds must be integers between 0 and 4294967295.')
    if options.epochs < 1:
        parser.error('--epochs must be positive.')
    device = torch.device(options.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Select --device cpu or install CUDA-enabled PyTorch.')

    args = Args(epochs=options.epochs)
    dataset = load_dataset(options.data_dir, device)
    output_dir = options.output_dir.resolve()
    runs_root = output_dir / 'runs'
    runs_root.mkdir(parents=True, exist_ok=True)
    experiment_dir = Path(mkdtemp(prefix='cmvga-', dir=runs_root))
    print(f'Experiment directory: {experiment_dir}')
    runs = []
    for seed in options.seeds:
        run = train_one_seed(seed, args, dataset, device, experiment_dir / f'seed_{seed}')
        runs.append(run)
    summary = aggregate_runs(runs, options.seeds)
    results = {
        'dataset': 'DDID_clean',
        'args': asdict(args),
        'experiment_dir': str(experiment_dir.relative_to(output_dir)),
        'runs': runs,
        'summary': summary,
        'test_results': summary['mean'],
    }
    if len(runs) == 1:
        results['best_epoch'] = runs[0]['best_epoch']
        results['best_val_auc'] = runs[0]['best_val_auc']
    write_results(experiment_dir / 'results.json', results)
    write_results(output_dir / 'results.json', results)
    print(f'Mean test metrics ({len(runs)} seeds): {summary["mean"]}')
    print(f'Results saved to {experiment_dir / "results.json"}')


if __name__ == '__main__':
    main()
