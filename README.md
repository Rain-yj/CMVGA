# CMVGA

Code for *A component-aware multimodal variational graph autoencoder for herbal medicine-drug interaction prediction*. The model combines herbal constituent fingerprints, multiple drug representations, and known interactions to score candidate herb–drug pairs. The model class is `HDINetV2` in `model.py`.

## Environment

Training and tuning use an NVIDIA GPU with CUDA-enabled PyTorch. Install PyTorch for your CUDA environment, then install the remaining Python packages:

```bash
python -m pip install torch-geometric scikit-learn numpy pandas rdkit tqdm transformers
```

Run all commands from the repository root.

## Prepare the data

The repository includes the raw tables in `DDID/`, the cleaned tables in `database/`, and the preprocessed training inputs in `dataset.zip`. To use the preprocessed inputs, extract the archive from the repository root:

```bash
python -m zipfile -e dataset.zip .
```

To regenerate features, choose one of the other starting points below.

| Available input | Files required | Commands |
| --- | --- | --- |
| Raw DDID tables in `DDID/` | `Drug Information.csv`, `Herb Information.csv`, `NP Information.csv`, `Interaction Information.csv`, `Food Information.csv` | Run `python clean_ddid.py`, then `python preprocess.py`. |
| Cleaned tables in `database/` | `DHI.csv`, `Drug_SMILES.csv`, `Drug_feature.csv`, `Herb_Finger_feature.csv`, `NP_Herb.csv` | Run `python preprocess.py`. |
| CMVGA training inputs in `dataset/` | Six NumPy feature/mask files, `drug_ids.pkl`, `herb_ids.pkl`, and `DHI.csv`, as produced by `preprocess.py` | Proceed to training. |

The cleaning script loads `seyonec/ChemBERTa-zinc-base-v1` through Hugging Face Transformers to generate drug embeddings. The first run needs access to the model weights or a copy in the local cache. If the Transformers import fails, the script substitutes 768-bit Morgan fingerprints, which changes the drug features.

The related HDI study distributes data archives in its [public repository](https://github.com/sisyyuan/HDI).

## Train and evaluate

```bash
python train.py
```

Training settings are defined in `train.py` in the `Args` class. The script saves the checkpoint selected by validation AUC to `checkpoint.pt`, evaluates it on the test split, and writes the metrics to `results.json`.

For the optional five-configuration sweep, run `python tune.py`. This writes `tuning_results.json` and copies the checkpoint for the configuration with the highest test MCC to `checkpoint.pt`.

On Windows, `run.bat` runs cleaning, preprocessing, and training in sequence. It activates a Conda environment named `yjtorch01`. To use a differently named environment, activate it and run the Python commands above.
