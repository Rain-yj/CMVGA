# -*- coding: utf-8 -*-
import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
import pandas as pd
import pickle
from tqdm import tqdm

DB_DIR = 'database'
OUT_DIR = 'dataset'
os.makedirs(OUT_DIR, exist_ok=True)


def compute_morgan_fp(smiles, radius=2, n_bits=2048):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        return np.array(fp, dtype=np.float32)
    return None


def compute_maccs(smiles):
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        fp = MACCSkeys.GenMACCSKeys(mol)
        return np.array(fp, dtype=np.float32)
    return None


def compute_descriptors(smiles):
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        desc = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.RingCount(mol),
            Descriptors.FractionCSP3(mol),
            Descriptors.HeavyAtomCount(mol),
            Descriptors.NumAromaticRings(mol),
        ]
        return np.array(desc, dtype=np.float32)
    return None


def main():
    print("=" * 60)
    print("Step 1: 计算药物多模态特征")
    print("=" * 60, flush=True)

    drug_smiles_df = pd.read_csv(f"{DB_DIR}/Drug_SMILES.csv")
    chemberta_feat = pd.read_csv(f"{DB_DIR}/Drug_feature.csv", index_col=0)

    drug_ids = chemberta_feat.index.tolist()
    smiles_map = dict(zip(drug_smiles_df['FHDI_Drug_ID'], drug_smiles_df['Canonical_SMILES']))

    n_drugs = len(drug_ids)
    morgan_feats = np.zeros((n_drugs, 2048), dtype=np.float32)
    maccs_feats = np.zeros((n_drugs, 167), dtype=np.float32)
    desc_feats = np.zeros((n_drugs, 10), dtype=np.float32)
    chemberta_feats = chemberta_feat.values.astype(np.float32)

    failed_drugs = []
    for i, drug_id in enumerate(tqdm(drug_ids, desc="Drug features")):
        smiles = smiles_map.get(drug_id, None)
        if smiles is None:
            failed_drugs.append(drug_id)
            continue
        morgan = compute_morgan_fp(smiles)
        if morgan is not None:
            morgan_feats[i] = morgan
        maccs = compute_maccs(smiles)
        if maccs is not None:
            maccs_feats[i] = maccs
        desc = compute_descriptors(smiles)
        if desc is not None:
            desc_feats[i] = desc

    desc_mean = desc_feats.mean(axis=0, keepdims=True)
    desc_std = desc_feats.std(axis=0, keepdims=True) + 1e-8
    desc_feats = (desc_feats - desc_mean) / desc_std

    np.save(f"{OUT_DIR}/drug_morgan.npy", morgan_feats)
    np.save(f"{OUT_DIR}/drug_maccs.npy", maccs_feats)
    np.save(f"{OUT_DIR}/drug_descriptors.npy", desc_feats)
    np.save(f"{OUT_DIR}/drug_chemberta.npy", chemberta_feats)

    print(f"药物特征: {n_drugs} 种药物, {len(failed_drugs)} 个失败", flush=True)
    print(f"  Morgan: ({n_drugs}, 2048)")
    print(f"  MACCS:  ({n_drugs}, 167)")
    print(f"  描述符: ({n_drugs}, 10)")
    print(f"  ChemBERTa: ({n_drugs}, 768)")

    print("\n" + "=" * 60)
    print("Step 2: 计算草药成分级特征")
    print("=" * 60, flush=True)

    np_herb_df = pd.read_csv(f"{DB_DIR}/NP_Herb.csv")
    herb_feat_orig = pd.read_csv(f"{DB_DIR}/Herb_Finger_feature.csv", index_col=0)
    herb_ids = herb_feat_orig.index.tolist()

    herb_np_map = {}
    for _, row in np_herb_df.iterrows():
        herb_id = row['FHDI_Herb_ID']
        if herb_id not in herb_np_map:
            herb_np_map[herb_id] = []
        herb_np_map[herb_id].append(row['SMILES'])

    MAX_NP_PER_HERB = 80
    NP_FP_DIM = 2048

    n_herbs = len(herb_ids)
    herb_np_features = np.zeros((n_herbs, MAX_NP_PER_HERB, NP_FP_DIM), dtype=np.float32)
    herb_np_masks = np.zeros((n_herbs, MAX_NP_PER_HERB), dtype=np.float32)
    herb_np_counts = []

    for i, herb_id in enumerate(tqdm(herb_ids, desc="Herb NP features")):
        smiles_list = herb_np_map.get(herb_id, [])
        count = 0
        for j, smiles in enumerate(smiles_list[:MAX_NP_PER_HERB]):
            morgan = compute_morgan_fp(smiles)
            if morgan is not None:
                herb_np_features[i, count] = morgan
                herb_np_masks[i, count] = 1.0
                count += 1
        herb_np_counts.append(count)
        if count == 0:
            herb_np_features[i, 0] = np.zeros(NP_FP_DIM, dtype=np.float32)
            herb_np_masks[i, 0] = 1.0

    np.save(f"{OUT_DIR}/herb_np_features.npy", herb_np_features)
    np.save(f"{OUT_DIR}/herb_np_masks.npy", herb_np_masks)

    print(f"草药特征: {n_herbs} 种草药", flush=True)
    print(f"  平均NP数: {np.mean(herb_np_counts):.1f}, 最多: {max(herb_np_counts)}, 最少: {min(herb_np_counts)}")
    print(f"  特征矩阵: ({n_herbs}, {MAX_NP_PER_HERB}, {NP_FP_DIM})")

    with open(f"{OUT_DIR}/drug_ids.pkl", "wb") as f:
        pickle.dump(drug_ids, f)
    with open(f"{OUT_DIR}/herb_ids.pkl", "wb") as f:
        pickle.dump(herb_ids, f)

    dhi = pd.read_csv(f"{DB_DIR}/DHI.csv")
    dhi.to_csv(f"{OUT_DIR}/DHI.csv", index=False)

    print(f"\n全部完成！输出到 {OUT_DIR}/", flush=True)
    print(f"  DHI.csv: {len(dhi)} 条交互")
    print(f"  drug_morgan.npy, drug_maccs.npy, drug_descriptors.npy, drug_chemberta.npy")
    print(f"  herb_np_features.npy, herb_np_masks.npy")
    print(f"  drug_ids.pkl, herb_ids.pkl")


if __name__ == "__main__":
    main()
