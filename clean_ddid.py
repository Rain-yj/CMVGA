# -*- coding: utf-8 -*-
import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import pandas as pd
import numpy as np
from collections import defaultdict

DDID_DIR = 'DDID'
OUT_DIR = 'database'
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# ============================================================
print("=" * 60)
print("第1步：读取DDID原始数据")
print("=" * 60, flush=True)

df_drug = pd.read_csv(f'{DDID_DIR}/Drug Information.csv')
df_herb = pd.read_csv(f'{DDID_DIR}/Herb Information.csv')
df_np = pd.read_csv(f'{DDID_DIR}/NP Information.csv')
df_interact = pd.read_csv(f'{DDID_DIR}/Interaction Information.csv')
df_food = pd.read_csv(f'{DDID_DIR}/Food Information.csv')

print(f"Drug Information: {len(df_drug)} 个药物")
print(f"Herb Information: {len(df_herb)} 个草药")
print(f"NP Information: {len(df_np)} 个天然产物")
print(f"Food Information: {len(df_food)} 个食物")
print(f"Interaction Information: {len(df_interact)} 条交互记录", flush=True)

# ============================================================
# ============================================================
print("\n" + "=" * 60)
print("第2步：筛选草药-药物相互作用")
print("=" * 60, flush=True)

print(f"\nType列分布:")
print(df_interact['Type'].value_counts().to_string(), flush=True)

herb_interactions = df_interact[df_interact['Food_Herb_ID'].str.startswith('H')].copy()
print(f"\n草药相关交互记录数: {len(herb_interactions)}")

herb_drug_pairs = herb_interactions[['Drug_ID', 'Drug_Name', 'Food_Herb_ID', 'Food_Herb_Name']].drop_duplicates(
    subset=['Drug_ID', 'Food_Herb_ID']
)
print(f"去重后的草药-药物对数: {len(herb_drug_pairs)}")

herb_ids_in_pairs = herb_drug_pairs['Food_Herb_ID'].unique()
drug_ids_in_pairs = herb_drug_pairs['Drug_ID'].unique()
print(f"涉及的草药数: {len(herb_ids_in_pairs)}")
print(f"涉及的药物数: {len(drug_ids_in_pairs)}", flush=True)

# ============================================================
# ============================================================
print("\n" + "=" * 60)
print("第3步：检查数据完整性")
print("=" * 60, flush=True)

drug_with_smiles = df_drug[df_drug['Canonical_SMILES'].notna()]
drug_smiles_map = dict(zip(drug_with_smiles['FHDI_Drug_ID'], drug_with_smiles['Canonical_SMILES']))
drug_name_map = dict(zip(df_drug['FHDI_Drug_ID'], df_drug['Drug_Name']))

drugs_have_smiles = set(drug_ids_in_pairs) & set(drug_smiles_map.keys())
drugs_no_smiles = set(drug_ids_in_pairs) - set(drug_smiles_map.keys())
print(f"药物有SMILES: {len(drugs_have_smiles)} / {len(drug_ids_in_pairs)}")
if drugs_no_smiles:
    print(f"无SMILES的药物数: {len(drugs_no_smiles)}")

herbs_with_np = set(df_np['FHDI_Herb_ID'].unique())
herbs_have_np = set(herb_ids_in_pairs) & herbs_with_np
herbs_no_np = set(herb_ids_in_pairs) - herbs_with_np
print(f"草药有NP数据: {len(herbs_have_np)} / {len(herb_ids_in_pairs)}")
if herbs_no_np:
    print(f"无NP的草药数: {len(herbs_no_np)}", flush=True)

# ============================================================
# ============================================================
print("\n" + "=" * 60)
print("第4步：清洗数据 - 保留有完整特征数据的记录")
print("=" * 60, flush=True)

valid_drugs = drugs_have_smiles
valid_herbs = herbs_have_np

clean_pairs = herb_drug_pairs[
    herb_drug_pairs['Drug_ID'].isin(valid_drugs) &
    herb_drug_pairs['Food_Herb_ID'].isin(valid_herbs)
].copy()

final_herbs = clean_pairs['Food_Herb_ID'].unique()
final_drugs = clean_pairs['Drug_ID'].unique()

print(f"╔══════════════════════════════════════╗")
print(f"║  清洗后的最终数据集统计              ║")
print(f"║  草药数量:    {len(final_herbs):<22} ║")
print(f"║  药物数量:    {len(final_drugs):<22} ║")
print(f"║  相互作用对:  {len(clean_pairs):<22} ║")
print(f"╚══════════════════════════════════════╝", flush=True)

# ============================================================
# ============================================================
print("\n" + "=" * 60)
print("第5步：生成database/文件")
print("=" * 60, flush=True)

clean_pairs.to_csv(os.path.join(OUT_DIR, 'DHI.csv'), index=False)
print(f"✓ DHI.csv: {len(clean_pairs)} 行")

all_drugs_with_smiles = df_drug[df_drug['Canonical_SMILES'].notna()].copy()
drug_smiles_rows = []
for _, row in all_drugs_with_smiles.iterrows():
    drug_smiles_rows.append({
        'FHDI_Drug_ID': row['FHDI_Drug_ID'],
        'Drug_Name': row['Drug_Name'],
        'Canonical_SMILES': row['Canonical_SMILES']
    })
df_drug_smiles = pd.DataFrame(drug_smiles_rows)
df_drug_smiles.to_csv(os.path.join(OUT_DIR, 'Drug_SMILES.csv'), index=False)
all_drug_ids = sorted(df_drug_smiles['FHDI_Drug_ID'].tolist())
print(f"✓ Drug_SMILES.csv: {len(df_drug_smiles)} 行（有交互: {len(final_drugs)}，孤立节点: {len(df_drug_smiles) - len(final_drugs)}）")

np_filtered = df_np[df_np['FHDI_Herb_ID'].isin(final_herbs)][['np_id', 'FHDI_Herb_ID', 'SMILES']].copy()
np_filtered = np_filtered.dropna(subset=['SMILES'])
np_filtered.to_csv(os.path.join(OUT_DIR, 'NP_Herb.csv'), index=False)
print(f"✓ NP_Herb.csv: {len(np_filtered)} 行")

np_per_herb = np_filtered.groupby('FHDI_Herb_ID').size()
print(f"  平均每个草药的NP数: {np_per_herb.mean():.1f}")
print(f"  最多: {np_per_herb.max()}, 最少: {np_per_herb.min()}", flush=True)

print("\n正在生成ChemBERTa药物特征...", flush=True)
try:
    from transformers import AutoTokenizer, AutoModel
    import torch

    model_name = "seyonec/ChemBERTa-zinc-base-v1"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    chemberta = AutoModel.from_pretrained(model_name)
    chemberta.eval()

    drug_ids_sorted = all_drug_ids
    drug_features = []

    for i, did in enumerate(drug_ids_sorted):
        smiles = drug_smiles_map[did]
        inputs = tokenizer(smiles, return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad():
            outputs = chemberta(**inputs)
            feat = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
        drug_features.append(feat)
        if (i + 1) % 100 == 0:
            print(f"  药物特征: {i+1}/{len(drug_ids_sorted)}", flush=True)

    drug_feat_array = np.array(drug_features)
    df_drug_feat = pd.DataFrame(drug_feat_array, index=drug_ids_sorted)
    df_drug_feat.to_csv(os.path.join(OUT_DIR, 'Drug_feature.csv'))
    print(f"✓ Drug_feature.csv: shape={drug_feat_array.shape}")

except ImportError:
    print("  ⚠ transformers未安装，使用Morgan指纹代替...")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    drug_ids_sorted = all_drug_ids
    drug_features = []
    for did in drug_ids_sorted:
        smiles = drug_smiles_map[did]
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=768)
            drug_features.append(np.array(fp, dtype=np.float32))
        else:
            drug_features.append(np.zeros(768, dtype=np.float32))

    drug_feat_array = np.array(drug_features)
    df_drug_feat = pd.DataFrame(drug_feat_array, index=drug_ids_sorted)
    df_drug_feat.to_csv(os.path.join(OUT_DIR, 'Drug_feature.csv'))
    print(f"✓ Drug_feature.csv (Morgan FP fallback): shape={drug_feat_array.shape}")

print("\n正在生成草药指纹特征...", flush=True)
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem
except:
    pass

herb_ids_sorted = sorted(final_herbs)
herb_features = []

for hid in herb_ids_sorted:
    np_smiles_list = np_filtered[np_filtered['FHDI_Herb_ID'] == hid]['SMILES'].tolist()
    fp_list = []
    for smiles in np_smiles_list:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=768)
                fp_list.append(np.array(fp, dtype=np.float32))
        except:
            continue
    if fp_list:
        herb_fp = np.zeros(768, dtype=np.float32)
        for fp in fp_list:
            herb_fp = np.maximum(herb_fp, fp)
        herb_features.append(herb_fp)
    else:
        herb_features.append(np.zeros(768, dtype=np.float32))

herb_feat_array = np.array(herb_features)
df_herb_feat = pd.DataFrame(herb_feat_array, index=herb_ids_sorted)
df_herb_feat.to_csv(os.path.join(OUT_DIR, 'Herb_Finger_feature.csv'))
print(f"✓ Herb_Finger_feature.csv: shape={herb_feat_array.shape}", flush=True)

# ============================================================
# ============================================================
print("\n" + "=" * 60)
print("最终数据集统计")
print("=" * 60)
print(f"  草药数: {len(final_herbs)}")
print(f"  药物数（图节点）: {len(all_drug_ids)}（有交互: {len(final_drugs)}）")
print(f"  相互作用对: {len(clean_pairs)}")
print(f"  天然产物数: {len(np_filtered)}")
print(f"\n输出目录: {OUT_DIR}/")
print(f"  ├── DHI.csv          ({len(clean_pairs)} 行)")
print(f"  ├── Drug_SMILES.csv  ({len(df_drug_smiles)} 行)")
print(f"  ├── Drug_feature.csv ({drug_feat_array.shape})")
print(f"  ├── NP_Herb.csv      ({len(np_filtered)} 行)")
print(f"  └── Herb_Finger_feature.csv ({herb_feat_array.shape})")
print("\n完成！", flush=True)
