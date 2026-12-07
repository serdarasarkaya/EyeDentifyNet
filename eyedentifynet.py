from matplotlib import axes
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import timm
import pandas as pd
import numpy as np
import os
import cv2
import random
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix
from torchvision import transforms
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from collections import Counter

warnings.filterwarnings('ignore')

# Klasör Hazırlığı
os.makedirs("gradcam_results", exist_ok=True)
os.makedirs("slice_attention", exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# 1. DİKEY DİLİMLEME (VERTICAL SLICING)
# ══════════════════════════════════════════════════════════════════════════════

class VerticalSliceTokenizer(nn.Module):
    """
    Görüntüyü dikey dilimlere ayırır ve her dilim için token embedding oluşturur
    """
    def __init__(self, img_size=384, num_slices=10, embed_dim=128):
        super().__init__()
        self.img_size = img_size
        self.num_slices = num_slices
        self.slice_width = img_size // num_slices  # 38
        self.embed_dim = embed_dim
        
        # Her dilim için ayrı embedding
        self.slice_embeddings = nn.Parameter(torch.randn(num_slices, embed_dim))
        
        # Dilim özelliklerini çıkarmak için CNN
        self.slice_encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(32, embed_dim),
            nn.GELU()
        )
        
        # Dilimler arası ilişkiyi öğrenmek için attention
        self.slice_attention = nn.MultiheadAttention(embed_dim, num_heads=8, batch_first=True)
        
        # Dilim önem skorları (öğrenilebilir)
        self.slice_importance = nn.Parameter(torch.ones(num_slices) / num_slices)
        
        # Tüm dilimleri aynı boyuta getirmek için interpolasyon
        self.target_slice_size = self.slice_width
        
    def extract_slices(self, x):
        """
        Görüntüyü dikey dilimlere ayır ve tüm dilimleri aynı boyuta getir
        x: [B, C, H, W]
        returns: [B, num_slices, C, H, target_width]
        """
        B, C, H, W = x.shape
        slices = []
        
        for i in range(self.num_slices):
            start_w = i * self.slice_width
            end_w = min(start_w + self.slice_width, W)
            
            slice_img = x[:, :, :, start_w:end_w]
            
            if slice_img.shape[3] != self.target_slice_size:
                slice_img = F.interpolate(slice_img, size=(H, self.target_slice_size), 
                                          mode='bilinear', align_corners=False)
            
            slices.append(slice_img)
        
        return torch.stack(slices, dim=1)
    
    def forward(self, x):
        B = x.size(0)
        
        # Dilimleri çıkar
        slices = self.extract_slices(x)
        
        # Her dilimi encode et
        slice_tokens = []
        for i in range(self.num_slices):
            slice_feat = self.slice_encoder(slices[:, i])
            slice_tokens.append(slice_feat)
        
        slice_tokens = torch.stack(slice_tokens, dim=1)
        
        # Dilim embedding'lerini ekle
        slice_tokens = slice_tokens + self.slice_embeddings.unsqueeze(0)
        
        # Dilimler arası attention
        attn_out, attn_weights = self.slice_attention(slice_tokens, slice_tokens, slice_tokens)
        
        # Dilim önem skorları
        slice_weights = F.softmax(self.slice_importance, dim=0).unsqueeze(0).expand(B, -1)
        
        # Ağırlıklı özellikler
        weighted_features = (attn_out * slice_weights.unsqueeze(-1)).sum(dim=1)
        
        return attn_out, slice_weights, weighted_features


# ══════════════════════════════════════════════════════════════════════════════
# 2. PATCH TABANLI VERİ ARTIRIMI
# ══════════════════════════════════════════════════════════════════════════════

def extract_patches(img_tensor, patch_size=64):
    C, H, W = img_tensor.shape
    n_h = H // patch_size
    n_w = W // patch_size
    
    patches = img_tensor.unfold(1, patch_size, patch_size).unfold(2, patch_size, patch_size)
    patches = patches.contiguous().view(C, n_h * n_w, patch_size, patch_size).permute(1, 0, 2, 3)
    
    return patches, n_h, n_w


def reconstruct_from_patches(patches, grid_h, grid_w, patch_size):
    C = patches.shape[1]
    patches = patches.view(grid_h, grid_w, C, patch_size, patch_size)
    patches = patches.permute(2, 0, 3, 1, 4).contiguous()
    img = patches.view(C, grid_h * patch_size, grid_w * patch_size)
    return img


def create_shuffled_patch_image(img_tensor, patch_size=64, shuffle_intensity=0.8):
    C, H, W = img_tensor.shape
    
    if H % patch_size != 0 or W % patch_size != 0:
        patch_size = 64
    
    patches, grid_h, grid_w = extract_patches(img_tensor, patch_size)
    n_patches = len(patches)
    
    n_shuffle = int(n_patches * shuffle_intensity)
    
    if n_shuffle > 1:
        shuffle_indices = torch.randperm(n_patches)[:n_shuffle]
        shuffled_subset = patches[shuffle_indices][torch.randperm(n_shuffle)]
        
        new_patches = patches.clone()
        new_patches[shuffle_indices] = shuffled_subset
        
        new_img = reconstruct_from_patches(new_patches, grid_h, grid_w, patch_size)
        
        alpha = random.uniform(0.6, 0.9)
        new_img = alpha * new_img + (1 - alpha) * img_tensor
        
        return new_img
    return img_tensor


def create_patch_dropout_image(img_tensor, patch_size=64, dropout_ratio=0.2):
    C, H, W = img_tensor.shape
    
    if H % patch_size != 0 or W % patch_size != 0:
        patch_size = 64
    
    patches, grid_h, grid_w = extract_patches(img_tensor, patch_size)
    n_patches = len(patches)
    
    n_drop = int(n_patches * dropout_ratio)
    
    if n_drop > 0:
        drop_indices = torch.randperm(n_patches)[:n_drop]
        new_patches = patches.clone()
        new_patches[drop_indices] = 0
        
        new_img = reconstruct_from_patches(new_patches, grid_h, grid_w, patch_size)
        return new_img
    
    return img_tensor


def create_advanced_patch_augmentation(img_tensor):
    strategies = ['shuffle', 'dropout']
    strategy = random.choice(strategies)
    
    if strategy == 'shuffle':
        intensity = random.uniform(0.5, 0.9)
        return create_shuffled_patch_image(img_tensor, patch_size=64, shuffle_intensity=intensity)
    else:
        dropout_ratio = random.uniform(0.1, 0.25)
        return create_patch_dropout_image(img_tensor, patch_size=64, dropout_ratio=dropout_ratio)


# ══════════════════════════════════════════════════════════════════════════════
# 3. DİLİM ATTENTION ile ZENGİNLEŞTİRİLMİŞ  MODEL
# ══════════════════════════════════════════════════════════════════════════════

class SliceAttentionAMSFuseBlock(nn.Module):
    """Dilim attention ile zenginleştirilmiş AMSFuse Block"""
    def __init__(self, dim, num_slices=10):
        super().__init__()
        self.fusion_conv = nn.Conv2d(dim * 2, dim, kernel_size=1)
        self.gate = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Dilim attention ağırlıklarını spatial olarak yaymak için
        self.slice_weight_proj = nn.Conv2d(num_slices, dim, kernel_size=1)
        
    def forward(self, global_feat, local_feat, slice_weights):
        if global_feat.shape[2:] != local_feat.shape[2:]:
            global_feat = F.interpolate(global_feat, size=local_feat.shape[2:], 
                                        mode='bilinear', align_corners=False)
        
        concat = torch.cat([global_feat, local_feat], dim=1)
        fused = self.fusion_conv(concat)
        gate_weight = self.gate(fused)
        
        B, C, H, W = fused.shape
        num_slices = slice_weights.shape[1]
        
        # slice_weights: [B, num_slices] -> [B, num_slices, 1, 1]
        slice_weights_spatial = slice_weights.unsqueeze(-1).unsqueeze(-1)
        slice_weights_expanded = slice_weights_spatial.expand(B, -1, H, W)
        
        # slice_weights'i feature boyutuna projekte et
        slice_attention = self.slice_weight_proj(slice_weights_expanded)
        
        # Combined attention
        combined_attention = torch.sigmoid(slice_attention)
        
        return fused * gate_weight * combined_attention


class SliceAttentionAMSFuseNetwork(nn.Module):
    def __init__(self, num_classes=5, img_size=384, num_slices=10):
        super().__init__()
        self.img_size = img_size
        self.target_grid = img_size // 32
        self.num_slices = num_slices
        
        # Vertical Slice Tokenizer
        self.slice_tokenizer = VerticalSliceTokenizer(img_size, num_slices, embed_dim=128)
        
        # Global Backbone: Swin Tiny
        self.global_backbone = timm.create_model('swin_tiny_patch4_window7_224', 
                                                   pretrained=True, features_only=True, 
                                                   img_size=img_size)
        
        # Local Backbone: ResNetRS-50
        self.local_backbone = timm.create_model('resnetrs50', pretrained=True, features_only=True)
        
        # Kanal tespiti
        with torch.no_grad():
            dummy = torch.randn(1, 3, img_size, img_size)
            g_out = self.global_backbone(dummy)[-1]
            l_out = self.local_backbone(dummy)[-1]
            self.g_ch = g_out.shape[-1] if g_out.dim() == 3 else g_out.shape[1]
            self.l_ch = l_out.shape[1]
            
        print(f"✅ Swin Tiny kanal sayısı: {self.g_ch}")
        print(f"✅ ResNetRS-50 kanal sayısı: {self.l_ch}")
        print(f"✅ Dikey Dilim Sayısı: {num_slices}")
        
        # Alignment katmanları
        self.align_global = nn.Conv2d(self.g_ch, 512, kernel_size=1)
        self.align_local = nn.Conv2d(self.l_ch, 512, kernel_size=1)
        
        # Dilim Attention AMSFuse Block
        self.slice_amsfuse = SliceAttentionAMSFuseBlock(512, num_slices)
        
        # Dilim token'larını feature ile birleştirme
        self.token_fusion = nn.Sequential(
            nn.Linear(512 + 128, 512),
            nn.GELU(),
            nn.Dropout(0.3)
        )
        
        # Integrated Attention Mechanism
        self.attn = nn.MultiheadAttention(embed_dim=512, num_heads=8, batch_first=True)
        self.norm = nn.LayerNorm(512)
        self.head = nn.Linear(512, num_classes)
        
        # Dilim önem skorlarını kaydetme
        self.last_slice_weights = None
        
        # Grad-CAM için
        self.gradients = None
        self.fused_features = None

    def activations_hook(self, grad): 
        self.gradients = grad

    def forward(self, x_orig, x_fold, return_features=False):
        B = x_orig.size(0)
        
        # Dikey dilimleme ve token oluştur
        slice_tokens, slice_weights, weighted_slice_features = self.slice_tokenizer(x_orig)
        self.last_slice_weights = slice_weights
        
        # Local branch (ResNetRS)
        local_feat = self.local_backbone(x_orig)[-1]
        
        # Global branch (Swin)
        global_feat = self.global_backbone(x_fold)[-1]
        
        # Swin tensor alignment
        if global_feat.dim() == 3:
            B, L, C = global_feat.shape
            global_feat = global_feat.transpose(1, 2).reshape(B, C, self.target_grid, self.target_grid).contiguous()
        
        # Boyut eşitleme
        if global_feat.shape[2:] != local_feat.shape[2:]:
            global_feat = F.interpolate(global_feat, size=local_feat.shape[2:], 
                                        mode='bilinear', align_corners=False)
        
        # Alignment
        global_aligned = self.align_global(global_feat)
        local_aligned = self.align_local(local_feat)
        
        # Dilim Attention AMSFuse Fusion
        fused = self.slice_amsfuse(global_aligned, local_aligned, slice_weights)
        
        # Dilim token'larını feature ile birleştir
        global_pooled = F.adaptive_avg_pool2d(fused, 1).view(B, -1)
        combined_features = self.token_fusion(torch.cat([global_pooled, weighted_slice_features], dim=1))
        
        # Feature'u spatial formata geri döndür
        combined_spatial = combined_features.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, fused.shape[2], fused.shape[3])
        fused = fused + combined_spatial
        
        # Grad-CAM için kaydet
        if fused.requires_grad:
            fused.register_hook(self.activations_hook)
        self.fused_features = fused
        
        # Integrated Attention
        flat_fused = fused.flatten(2).transpose(1, 2)
        attn_out, _ = self.attn(flat_fused, flat_fused, flat_fused)
        attn_out = self.norm(attn_out + flat_fused)
        
        output = self.head(attn_out.mean(dim=1))
        
        if return_features:
            return output, flat_fused.mean(dim=1), fused
        
        return output
    
    def get_slice_importance(self):
        if self.last_slice_weights is not None:
            return self.last_slice_weights.detach().cpu().numpy()
        return None


# ══════════════════════════════════════════════════════════════════════════════
# 4. DATASET
# ══════════════════════════════════════════════════════════════════════════════

class PatchAugmentedDataset(Dataset):
    def __init__(self, paths, labels, transform=None, is_train=True, 
                 use_patch_augmentation=True):
        self.paths = paths
        self.labels = labels
        self.transform = transform
        self.is_train = is_train
        self.use_patch_augmentation = use_patch_augmentation
        self.minority_labels = [1, 3, 4]
        
        if is_train and use_patch_augmentation:
            minority_count = sum(1 for l in labels if l in self.minority_labels)
            print(f"\n📊 PATCH AUGMENTASYON AKTİF:")
            print(f"   Azınlık sınıf görüntü sayısı: {minority_count}")
            print(f"   Augmentation olasılığı: %70")
        
    def __len__(self): 
        return len(self.paths)
    
    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            img_tensor = self.transform(img)
        else:
            img_tensor = transforms.ToTensor()(img)
        
        if self.is_train and self.use_patch_augmentation and label in self.minority_labels:
            if random.random() < 0.7:
                img_tensor = create_advanced_patch_augmentation(img_tensor)
        
        return img_tensor, img_tensor, label


# ══════════════════════════════════════════════════════════════════════════════
# 5. VERİ HAZIRLAMA (SMOTE İLE)
# ══════════════════════════════════════════════════════════════════════════════

def prepare_data_with_smote(csv_path, img_dir, test_size=0.15, random_state=42, use_smote=True):
    df = pd.read_csv(csv_path)
    df['path'] = df['id_code'].apply(lambda x: os.path.join(img_dir, f"{x}.png"))
    df = df[df['path'].apply(os.path.exists)].reset_index(drop=True)
    
    print("="*60)
    print("📊 ORİJİNAL VERİ SETİ SINIF DAĞILIMI")
    print("="*60)
    class_names = ['No DR (0)', 'Mild (1)', 'Moderate (2)', 'Severe (3)', 'PDR (4)']
    for i, name in enumerate(class_names):
        count = (df['diagnosis'] == i).sum()
        print(f"   {name}: {count} ({count/len(df)*100:.1f}%)")
    
    X_train, X_val, y_train, y_val = train_test_split(
        df['path'].values,
        df['diagnosis'].values,
        test_size=test_size,
        stratify=df['diagnosis'],
        random_state=random_state
    )
    
    print("\n" + "="*60)
    print("📊 TRAIN SETİ (Split Sonrası)")
    print("="*60)
    train_counts = Counter(y_train)
    for i, name in enumerate(class_names):
        print(f"   {name}: {train_counts[i]} ({train_counts[i]/len(y_train)*100:.1f}%)")
    
    if use_smote:
        print("\n" + "="*60)
        print("🔄 SMOTE OVERSAMPLING UYGULANIYOR...")
        print("="*60)
        
        severe_indices = [i for i, l in enumerate(y_train) if l == 3]
        pdr_indices = [i for i, l in enumerate(y_train) if l == 4]
        
        print(f"   Severe (3) örnek sayısı: {len(severe_indices)}")
        print(f"   PDR (4) örnek sayısı: {len(pdr_indices)}")
        
        severe_target = int(train_counts[2])
        pdr_target = int(train_counts[2])
        
        severe_samples = []
        if len(severe_indices) > 0 and severe_target > len(severe_indices):
            repeat_times = severe_target // len(severe_indices)
            remainder = severe_target % len(severe_indices)
            for _ in range(repeat_times):
                severe_samples.extend([X_train[i] for i in severe_indices])
            if remainder > 0:
                severe_samples.extend([X_train[i] for i in severe_indices[:remainder]])
        
        pdr_samples = []
        if len(pdr_indices) > 0 and pdr_target > len(pdr_indices):
            repeat_times = pdr_target // len(pdr_indices)
            remainder = pdr_target % len(pdr_indices)
            for _ in range(repeat_times):
                pdr_samples.extend([X_train[i] for i in pdr_indices])
            if remainder > 0:
                pdr_samples.extend([X_train[i] for i in pdr_indices[:remainder]])
        
        synthetic_paths = []
        synthetic_labels = []
        
        if len(severe_samples) > 0:
            synthetic_paths.extend(severe_samples)
            synthetic_labels.extend([3] * len(severe_samples))
            print(f"   Severe için üretilen sentetik örnek: {len(severe_samples)}")
        
        if len(pdr_samples) > 0:
            synthetic_paths.extend(pdr_samples)
            synthetic_labels.extend([4] * len(pdr_samples))
            print(f"   PDR için üretilen sentetik örnek: {len(pdr_samples)}")
        
        X_train = np.concatenate([X_train, synthetic_paths]) if synthetic_paths else X_train
        y_train = np.concatenate([y_train, synthetic_labels]) if synthetic_labels else y_train
        
        print(f"\n✅ SMOTE Sonrası Train Seti:")
        augmented_counts = Counter(y_train)
        for i, name in enumerate(class_names):
            print(f"   {name}: {augmented_counts[i]} ({augmented_counts[i]/len(y_train)*100:.1f}%)")
    
    print(f"\n✅ Train: {len(X_train)} | Validation: {len(X_val)}")
    
    class_weights = {cls: 1.0/count for cls, count in Counter(y_train).items()}
    sample_weights = [class_weights[label] for label in y_train]
    
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    return X_train, X_val, y_train, y_val, sampler


# ══════════════════════════════════════════════════════════════════════════════
# 6. GRAD-CAM VE DİLİM ATTENTION GÖRSELLEŞTİRME
# ══════════════════════════════════════════════════════════════════════════════

def plot_gradcam_panel(model, dataset, device, n=10):
    model.eval()
    
    indices = random.sample(range(len(dataset)), min(n, len(dataset)))
    n_cols = 5
    n_rows = (len(indices) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    correct_count = 0
    
    for i, idx in enumerate(indices):
        row = i // n_cols
        col = i % n_cols
        
        x, _, lbl = dataset[idx]
        x = x.unsqueeze(0).to(device)
        
        out = model(x, x)
        pred = out.argmax(1).item()
        
        if pred == lbl:
            correct_count += 1
        
        model.zero_grad()
        out[:, pred].backward()
        
        if model.gradients is not None and model.fused_features is not None:
            gradients = model.gradients
            activations = model.fused_features
            
            weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
            heatmap = torch.sum(weights * activations, dim=1).squeeze()
            heatmap = heatmap.detach().cpu().numpy()
            heatmap = np.maximum(heatmap, 0)
            heatmap = heatmap / (np.max(heatmap) + 1e-8)
            
            img = x.squeeze(0).permute(1, 2, 0).cpu().numpy()
            img = (img - img.min()) / (img.max() - img.min())
            
            heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
            heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
            heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
            
            result = heatmap_colored * 0.4 + np.uint8(255 * img) * 0.6
            
            axes[row, col].imshow(result.astype(np.uint8))
            color = 'green' if lbl == pred else 'red'
            axes[row, col].set_title(f"True: {lbl} | Pred: {pred}", color=color, fontsize=10)
            axes[row, col].axis('off')
    
    for i in range(len(indices), n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].axis('off')
    
    plt.suptitle(f'Grad-CAM - Slice Attention Model (Acc: {correct_count}/{len(indices)} = {correct_count/len(indices)*100:.1f}%)', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('gradcam_results/gradcam_panel.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    return correct_count / len(indices)


def visualize_slice_attention(model, dataset, device, n=5):
    model.eval()
    
    indices = random.sample(range(len(dataset)), min(n, len(dataset)))
    fig, axes = plt.subplots(n, 2, figsize=(15, 4 * n))
    
    all_slice_weights = []
    
    for i, idx in enumerate(indices):
        x, _, lbl = dataset[idx]
        x = x.unsqueeze(0).to(device)
        
        with torch.no_grad():
            _ = model(x, x)
            slice_weights = model.get_slice_importance()
        
        if slice_weights is not None:
            slice_weights = slice_weights[0]
            all_slice_weights.append(slice_weights)
            
            img = x.squeeze(0).permute(1, 2, 0).cpu().numpy()
            img = (img - img.min()) / (img.max() - img.min())
            
            axes[i, 0].imshow(img)
            axes[i, 0].set_title(f"Original Image - Class {lbl}")
            axes[i, 0].axis('off')
            
            positions = np.arange(len(slice_weights))
            colors = plt.cm.RdYlGn(slice_weights)
            axes[i, 1].bar(positions, slice_weights, color=colors)
            axes[i, 1].set_xlabel('Slice Index (Left to Right)')
            axes[i, 1].set_ylabel('Importance Weight')
            axes[i, 1].set_title(f'Slice Importance Weights - Class {lbl}')
            axes[i, 1].set_xticks(positions)
            axes[i, 1].grid(True, alpha=0.3)
            
            top_indices = np.argsort(slice_weights)[-3:][::-1]
            for idx_top in top_indices:
                axes[i, 1].axvline(x=idx_top, color='red', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig('slice_attention_weights.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    if all_slice_weights:
        avg_weights = np.mean(all_slice_weights, axis=0)
        plt.figure(figsize=(12, 5))
        plt.bar(range(len(avg_weights)), avg_weights, color=plt.cm.RdYlGn(avg_weights))
        plt.xlabel('Slice Index (Left to Right)')
        plt.ylabel('Average Importance Weight')
        plt.title('Average Slice Importance Across Samples')
        plt.xticks(range(len(avg_weights)))
        plt.grid(True, alpha=0.3)
        plt.savefig('average_slice_weights.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        print("\n📊 Ortalama Dilim Önem Skorları:")
        for i, w in enumerate(avg_weights):
            bar = '█' * int(w * 50)
            print(f"   Dilim {i:2d}: {w:.4f} {bar}")


# ══════════════════════════════════════════════════════════════════════════════
# 7. EĞİTİM FONKSİYONLARI
# ══════════════════════════════════════════════════════════════════════════════

def train_epoch(model, loader, optimizer, criterion, device, epoch):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(loader, desc=f'Training Epoch {epoch+1}')
    for x_orig, x_fold, labels in pbar:
        x_orig = x_orig.to(device)
        x_fold = x_fold.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(x_orig, x_fold)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{100.*correct/total:.2f}%"})
    
    return total_loss / len(loader), 100. * correct / total


def validate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(loader, desc='Validating')
        for x_orig, x_fold, labels in pbar:
            x_orig = x_orig.to(device)
            x_fold = x_fold.to(device)
            labels = labels.to(device)
            
            outputs = model(x_orig, x_fold)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            acc = (predicted == labels).float().mean().item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{100.*acc:.2f}%"})
    
    return total_loss / len(loader), all_preds, all_labels


# ══════════════════════════════════════════════════════════════════════════════
# 8. ANA EĞİTİM FONKSİYONU
# ══════════════════════════════════════════════════════════════════════════════

def run_training(use_smote=True, num_slices=10):
    IMG_SIZE = 384
    CSV_PATH = "/home/kozlu/serdar/data/train.csv"
    IMG_DIR = "/home/kozlu/serdar/data/train_images"
    
    train_paths, val_paths, train_labels, val_labels, sampler = prepare_data_with_smote(
        CSV_PATH, IMG_DIR, test_size=0.15, use_smote=use_smote
    )
    
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_dataset = PatchAugmentedDataset(
        train_paths, train_labels, transform, 
        is_train=True, 
        use_patch_augmentation=True
    )
    val_dataset = PatchAugmentedDataset(
        val_paths, val_labels, val_transform, 
        is_train=False,
        use_patch_augmentation=False
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=16, 
        sampler=sampler,
        num_workers=2, 
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=16, 
        shuffle=False, 
        num_workers=2, 
        pin_memory=True
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    
    model = SliceAttentionAMSFuseNetwork(num_classes=5, img_size=IMG_SIZE, num_slices=num_slices).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n📊 Model Parametreleri:")
    print(f"   Toplam parametre: {total_params:,}")
    print(f"   Eğitilebilir parametre: {trainable_params:,}")
    
    train_criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    val_criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    
    best_acc = 0.0
    best_qwk = 0.0
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_qwk': []}
    
    print("\n" + "="*60)
    print("🚀 EĞİTİM BAŞLIYOR - SLICE ATTENTION MODEL")
    print("="*60)
    print(f"📌 Dikey Dilim Sayısı: {num_slices}")
    print("📌 Global Backbone: Swin Tiny")
    print("📌 Local Backbone: ResNetRS-50")
    print("📌 Slice-Aware AMSFuse Fusion")
    print("="*60)
    print("🎯 VERİ ARTIRIMI: SMOTE + Patch Augmentation")
    print("="*60 + "\n")
    
    for epoch in range(50):
        print(f"\n📌 Epoch {epoch+1}/50")
        print("-"*50)
        
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, train_criterion, device, epoch
        )
        
        val_loss, val_preds, val_labels = validate_epoch(
            model, val_loader, val_criterion, device
        )
        
        val_acc = accuracy_score(val_labels, val_preds)
        val_qwk = cohen_kappa_score(val_labels, val_preds, weights='quadratic')
        
        scheduler.step()
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_qwk'].append(val_qwk)
        
        print(f"\n📊 Epoch {epoch+1} Sonuçları:")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"   Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | QWK: {val_qwk:.4f}")
        
        print(f"\n📋 Sınıf Bazlı Performans:")
        print(classification_report(val_labels, val_preds, 
                                    target_names=['No DR', 'Mild', 'Moderate', 'Severe', 'PDR'],
                                    digits=4))
        
        if val_acc > best_acc:
            best_acc = val_acc
            best_qwk = val_qwk
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'best_qwk': best_qwk,
                'epoch': epoch + 1,
                'history': history
            }, 'best_model.pth')
            print(f"\n🌟 En İyi Model Kaydedildi! (Acc: {best_acc:.4f}, QWK: {best_qwk:.4f})")
    
    # Final değerlendirme
    print("\n" + "="*60)
    print("📊 FİNAL DEĞERLENDİRME")
    print("="*60)
    
    checkpoint = torch.load('best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    _, final_preds, final_labels = validate_epoch(model, val_loader, val_criterion, device)
    final_acc = accuracy_score(final_labels, final_preds)
    final_qwk = cohen_kappa_score(final_labels, final_preds, weights='quadratic')
    
    print(f"\n🏆 FİNAL METRİKLER:")
    print(f"   Accuracy: {final_acc:.4f}")
    print(f"   Quadratic Kappa: {final_qwk:.4f}")
    
    print(f"\n📋 FİNAL SINIF BAZLI RAPOR:")
    print(classification_report(final_labels, final_preds, 
                                target_names=['No DR', 'Mild', 'Moderate', 'Severe', 'PDR'],
                                digits=4))
    
    cm = confusion_matrix(final_labels, final_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No DR', 'Mild', 'Moderate', 'Severe', 'PDR'],
                yticklabels=['No DR', 'Mild', 'Moderate', 'Severe', 'PDR'])
    plt.title('Confusion Matrix - Slice Attention Model')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Grafik çizmeden önce (satır ~1240 öncesine ekleyin)
    print("Val Acc values:", history['val_acc'])
    print("Train Acc values:", history['train_acc'])
    # Eğitim grafikleri
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Loss grafiği
    axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curves')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
# Loss için ylim otomatik

    train_acc_normalized = [acc / 100 for acc in history['train_acc']]
# Accuracy grafiği - İKİSİ DE ONDALIK, y ekseni 0-1
    axes[1].plot(train_acc_normalized, label='Train Acc', linewidth=2, color='blue')
    axes[1].plot(history['val_acc'], label='Val Acc', linewidth=2, color='red')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Accuracy Curves')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1])  # 0-1 arası (ondalık için)

# QWK grafiği
    axes[2].plot(history['val_qwk'], label='QWK', color='purple', linewidth=2)
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('QWK Score')
    axes[2].set_title('Quadratic Weighted Kappa')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim([-1, 1])

    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    # Grad-CAM
    print("\n" + "="*60)
    print("🎯 GRAD-CAM GÖRSELLEŞTİRME (12 Validation Örneği)")
    print("="*60)
    gradcam_acc = plot_gradcam_panel(model, val_dataset, device, n=12)
    
    # Dilim Attention görselleştirme
    print("\n" + "="*60)
    print("🗂️ DİLİM ATTENTION AĞIRLIKLARI")
    print("="*60)
    visualize_slice_attention(model, val_dataset, device, n=8)
    
    results_df = pd.DataFrame({
        'epoch': range(1, len(history['val_acc']) + 1),
        'train_loss': history['train_loss'],
        'train_acc': history['train_acc'],
        'val_loss': history['val_loss'],
        'val_acc': history['val_acc'],
        'val_qwk': history['val_qwk']
    })
    results_df.to_csv('training_history.csv', index=False)
    
    final_results = {
        'best_epoch': checkpoint['epoch'],
        'best_acc': best_acc,
        'best_qwk': best_qwk,
        'final_acc': final_acc,
        'final_qwk': final_qwk,
        'gradcam_acc': gradcam_acc,
        'num_slices': num_slices
    }
    pd.DataFrame([final_results]).to_csv('final_results.csv', index=False)
    
    print("\n✅ Eğitim tamamlandı!")
    print(f"   En iyi Validation Accuracy: {best_acc:.4f}")
    print(f"   En iyi QWK: {best_qwk:.4f}")
    print(f"   Grad-CAM Doğruluk: {gradcam_acc:.2%}")
    
    return model, history


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    try:
        model, history = run_training(use_smote=True, num_slices=10)
        print("\n🎉 Eğitim başarıyla tamamlandı!")
    except Exception as e:
        print(f"\n❌ Hata: {e}")
        import traceback
        traceback.print_exc()