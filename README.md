# EyeDentifyNet

Source code for the manuscript *"EyeDentifyNet: Slice-Aware Feature Enhancement for Region-Guided CNN–Transformer Fusion in Diabetic Retinopathy Grading"* (S. Asarkaya, M. Kaya, Tokat Gaziosmanpasa University).

EyeDentifyNet combines a ResNetRS50 (local) stream and a Swin-Tiny (global) stream. A vertical slice tokenizer splits the fundus image into ten vertical slices, encodes each slice as a token and models inter-slice dependencies with multi-head attention. Learned slice importance weights are used in the Slice-Aware Feature Enhancement (SAFE) block that gates the fused CNN–Transformer features. Patch shuffle and patch dropout are applied to minority-class training images.

## Requirements

- Python 3.9+
- PyTorch, torchvision, timm
- numpy, pandas, scikit-learn, opencv-python, Pillow, matplotlib, seaborn, tqdm

```bash
pip install -r requirements.txt
```

## Data

The experiments use the publicly available APTOS-2019 dataset (also Messidor-2 and the Kaggle Eye Diseases Classification dataset). Download APTOS-2019 and set the paths in `run_training()`:

```python
CSV_PATH = "path/to/train.csv"        # columns: id_code, diagnosis
IMG_DIR  = "path/to/train_images"     # <id_code>.png
```

The data are split into 85% training and 15% validation with stratified sampling (`random_state=42`).

## Training

```bash
python eyedentifynet.py
```

The script trains for 50 epochs (AdamW, cosine annealing with warm restarts, batch size 16, input size 384×384), saves the best checkpoint to `best_model.pth`, and writes the confusion matrix, training curves, Grad-CAM panels, slice-importance plots, `training_history.csv` and `final_results.csv`.

## License

Released for academic research use. Please cite the paper if you use this code.
