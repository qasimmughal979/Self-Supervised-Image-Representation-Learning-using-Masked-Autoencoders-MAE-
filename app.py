import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import io
import os

# ============================================================
# Model Architecture (same as notebook)
# ============================================================

class PatchEmbed(nn.Module):
    def __init__(self, patch_dim=768, embed_dim=768):
        super().__init__()
        self.proj = nn.Linear(patch_dim, embed_dim)
    def forward(self, x):
        return self.proj(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads=12):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        out = self.proj(out)
        return out


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio),
            nn.GELU(),
            nn.Linear(dim * mlp_ratio, dim)
        )
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ViTEncoder(nn.Module):
    def __init__(self, patch_dim=768, embed_dim=768, depth=12,
                 heads=12, num_patches=196):
        super().__init__()
        self.patch_embed = PatchEmbed(patch_dim, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim) * 0.02)
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, heads) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x, ids_keep):
        x = self.patch_embed(x)
        B, N_vis, D = x.shape
        pos = self.pos_embed.expand(B, -1, -1)
        pos_vis = torch.gather(pos, dim=1,
                               index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
        x = x + pos_vis
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x


class ViTDecoder(nn.Module):
    def __init__(self, num_patches=196, encoder_dim=768,
                 decoder_dim=384, depth=12, heads=6, patch_dim=768):
        super().__init__()
        self.proj = nn.Linear(encoder_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, decoder_dim) * 0.02)
        self.blocks = nn.ModuleList([
            TransformerBlock(decoder_dim, heads) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(decoder_dim)
        self.head = nn.Linear(decoder_dim, patch_dim)

    def forward(self, x, ids_restore):
        B, N_vis, _ = x.shape
        x = self.proj(x)
        num_mask = ids_restore.shape[1] - N_vis
        mask_tokens = self.mask_token.repeat(B, num_mask, 1)
        x_ = torch.cat([x, mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1,
                           index=ids_restore.unsqueeze(-1).expand(-1, -1, x_.shape[2]))
        x = x_ + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        x = self.head(x)
        return x


class MAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ViTEncoder()
        self.decoder = ViTDecoder()

    def forward(self, images):
        patches = patchify(images)
        B, N, D = patches.shape
        len_keep = int(N * 0.25)

        noise = torch.rand(B, N, device=images.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]

        visible = torch.gather(patches, dim=1,
                               index=ids_keep.unsqueeze(-1).expand(-1, -1, D))

        mask = torch.ones(B, N, device=images.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)

        latent = self.encoder(visible, ids_keep)
        pred = self.decoder(latent, ids_restore)
        return pred, patches, mask


# ============================================================
# Helper functions
# ============================================================

def patchify(images, patch_size=16):
    B, C, H, W = images.shape
    h, w = H // patch_size, W // patch_size
    x = images.reshape(B, C, h, patch_size, w, patch_size)
    x = x.permute(0, 2, 4, 3, 5, 1)
    x = x.reshape(B, h * w, patch_size * patch_size * C)
    return x


def unpatchify(patches, patch_size=16):
    B, N, D = patches.shape
    h = w = int(np.sqrt(N))
    x = patches.reshape(B, h, w, patch_size, patch_size, 3)
    x = x.permute(0, 5, 1, 3, 2, 4)
    x = x.reshape(B, 3, h * patch_size, w * patch_size)
    return x


MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=MEAN.tolist(), std=STD.tolist())
])


def denorm_numpy(img_tensor):
    """Convert a (3, H, W) normalized tensor to (H, W, 3) numpy in [0,1]."""
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * STD + MEAN
    return np.clip(img, 0, 1)


def compute_psnr(orig, recon):
    mse = np.mean((orig - recon) ** 2)
    if mse == 0:
        return float('inf')
    return 10 * np.log10(1.0 / mse)


def compute_ssim_simple(img1, img2, window_size=7):
    """Simple SSIM computation."""
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    mu1 = np.mean(img1)
    mu2 = np.mean(img2)
    sigma1_sq = np.var(img1)
    sigma2_sq = np.var(img2)
    sigma12 = np.mean((img1 - mu1) * (img2 - mu2))

    num = (2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)
    den = (mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2)
    return num / den


# ============================================================
# Load model
# ============================================================

@st.cache_resource
def load_model():
    model = MAE()
    checkpoint_path = "mae_checkpoint.pth"

    if not os.path.exists(checkpoint_path):
        st.error(f"Checkpoint not found at `{checkpoint_path}`. "
                 f"Place `mae_checkpoint.pth` in the same directory as this app.")
        return None

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # also load loss history if available
    loss_history = checkpoint.get('loss_history', [])
    val_loss_history = checkpoint.get('val_loss_history', [])

    return model, loss_history, val_loss_history


# ============================================================
# Streamlit App
# ============================================================

st.set_page_config(
    page_title="MAE - Masked Autoencoder Demo",
    page_icon="🎭",
    layout="wide"
)

# custom CSS
st.markdown("""
<style>
    .main-title {
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        margin-bottom: 0;
    }
    .subtitle {
        text-align: center;
        color: #888;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        border: 1px solid #333;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #667eea;
    }
    .metric-label {
        color: #aaa;
        font-size: 0.9rem;
    }
    .stImage > div > img {
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">🎭 Masked Autoencoder (MAE)</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Self-Supervised Image Representation Learning — ViT-Base Encoder + ViT-Small Decoder</p>', unsafe_allow_html=True)

# load model
result = load_model()

if result is None:
    st.stop()

model, loss_history, val_loss_history = result

# sidebar
st.sidebar.header("⚙️ Settings")
mask_ratio = st.sidebar.slider("Mask Ratio", 0.5, 0.9, 0.75, 0.05,
                                help="Fraction of patches to mask (default 75%)")

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Model Info")
enc_p = sum(p.numel() for p in model.encoder.parameters())
dec_p = sum(p.numel() for p in model.decoder.parameters())
st.sidebar.markdown(f"**Encoder:** {enc_p/1e6:.1f}M params")
st.sidebar.markdown(f"**Decoder:** {dec_p/1e6:.1f}M params")
st.sidebar.markdown(f"**Total:** {(enc_p+dec_p)/1e6:.1f}M params")
st.sidebar.markdown(f"**Mask Ratio:** {mask_ratio*100:.0f}%")
st.sidebar.markdown(f"**Patch Size:** 16×16")
st.sidebar.markdown(f"**Image Size:** 224×224")

# tabs
tab1, tab2, tab3 = st.tabs(["🖼️ Reconstruct", "📈 Training Curves", "ℹ️ About"])

with tab1:
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

    if uploaded:
        image = Image.open(uploaded).convert("RGB")

        # preprocess
        img_tensor = preprocess(image).unsqueeze(0)  # (1, 3, 224, 224)

        with torch.no_grad():
            patches = patchify(img_tensor)
            B, N, D = patches.shape
            len_keep = int(N * (1 - mask_ratio))

            noise = torch.rand(B, N)
            ids_shuffle = torch.argsort(noise, dim=1)
            ids_restore = torch.argsort(ids_shuffle, dim=1)
            ids_keep = ids_shuffle[:, :len_keep]

            visible = torch.gather(patches, dim=1,
                                   index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
            mask = torch.ones(B, N)
            mask[:, :len_keep] = 0
            mask = torch.gather(mask, dim=1, index=ids_restore)

            latent = model.encoder(visible, ids_keep)
            pred = model.decoder(latent, ids_restore)
            recon_img = unpatchify(pred)

        # build masked image
        masked_patches = patches.clone()
        masked_patches[mask.unsqueeze(-1).expand_as(patches).bool()] = 0
        masked_img = unpatchify(masked_patches)

        # convert to numpy
        orig_np = denorm_numpy(img_tensor[0])
        masked_np = denorm_numpy(masked_img[0])
        recon_np = denorm_numpy(recon_img[0])

        # display
        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(masked_np, caption=f"Masked Input ({mask_ratio*100:.0f}% removed)",
                     use_container_width=True)
        with col2:
            st.image(recon_np, caption="MAE Reconstruction",
                     use_container_width=True)
        with col3:
            st.image(orig_np, caption="Original (224×224)",
                     use_container_width=True)

        # metrics
        psnr = compute_psnr(orig_np, recon_np)
        ssim = compute_ssim_simple(orig_np, recon_np)

        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("PSNR", f"{psnr:.2f} dB")
        m2.metric("SSIM", f"{ssim:.4f}")
        m3.metric("Patches Visible", f"{len_keep}/{N}")
        m4.metric("Patches Masked", f"{N - len_keep}/{N}")

    else:
        st.info("👆 Upload an image above to see the MAE reconstruction in action!")

with tab2:
    if loss_history:
        fig, ax = plt.subplots(figsize=(10, 5))
        epochs = range(1, len(loss_history) + 1)
        ax.plot(epochs, loss_history, linewidth=2, label='Train Loss', color='#667eea')
        if val_loss_history:
            ax.plot(epochs, val_loss_history, linewidth=2, label='Val Loss', color='#f093fb')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Reconstruction Loss (MSE)', fontsize=12)
        ax.set_title('MAE Training & Validation Loss', fontsize=14)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)

        col1, col2 = st.columns(2)
        col1.metric("Final Train Loss", f"{loss_history[-1]:.6f}")
        if val_loss_history:
            col2.metric("Final Val Loss", f"{val_loss_history[-1]:.6f}")
    else:
        st.warning("No training history found in checkpoint.")

with tab3:
    st.markdown("""
    ### Architecture

    | Component | Configuration |
    |---|---|
    | **Encoder** | ViT-Base: dim=768, depth=12, heads=12, ~86M params |
    | **Decoder** | ViT-Small: dim=384, depth=12, heads=6, ~22M params |
    | **Mask Ratio** | 75% (adjustable in sidebar) |
    | **Image Size** | 224×224, Patch Size 16×16 |

    ### How MAE Works

    1. Input image is split into 16×16 patches (196 total)
    2. 75% of patches are randomly masked
    3. Only the visible 25% are fed to the encoder
    4. Decoder receives encoder output + learnable mask tokens
    5. Decoder reconstructs all patches including masked ones
    6. Loss is computed only on masked patches (MSE)

    ### Training Details

    - **Optimizer:** AdamW (lr=1e-4, weight_decay=0.05)
    - **Scheduler:** Linear warmup (10 epochs) + Cosine decay
    - **Mixed Precision:** Yes
    - **Dataset:** TinyImageNet (100k images, 200 classes)
    """)
