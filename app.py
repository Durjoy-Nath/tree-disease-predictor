import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

# ==========================
# MODEL DEFINITIONS
# ==========================

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=256):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, embed_dim)
        )

    def forward(self, x):
        B = x.shape[0]
        # (B, 3, H, W) -> (B, D, H', W') -> (B, N, D)
        x = self.proj(x).flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, D)
        x = torch.cat((cls_tokens, x), dim=1)          # (B, N+1, D)
        x = x + self.pos_embed
        return x


class LightweightViT(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        num_classes=38,
        embed_dim=256,
        depth=6,
        num_heads=4
    ):
        super().__init__()
        self.patch_embed = PatchEmbedding(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=3,
            embed_dim=embed_dim
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=512,
            activation="gelu",
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=depth
        )

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)       # (B, N+1, D)
        x = self.transformer(x)       # (B, N+1, D)
        x = self.norm(x)
        cls_token = x[:, 0]           # (B, D)
        logits = self.head(cls_token) # (B, num_classes)
        return logits


# ==========================
# CONFIG
# ==========================

MODEL_PATH = "best_vit_model.pt"
CLASS_NAMES_PATH = "class_names.txt"
IMAGE_SIZE = 224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================
# UTILS
# ==========================

def get_transform():
    return T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


@st.cache_resource
def load_class_names(path: str):
    with open(path, "r") as f:
        classes = [line.strip() for line in f.readlines() if line.strip()]
    return classes


@st.cache_resource
def load_model_and_classes():
    class_names = load_class_names(CLASS_NAMES_PATH)

    model = LightweightViT(
        img_size=IMAGE_SIZE,
        patch_size=16,
        num_classes=len(class_names),
        embed_dim=256,
        depth=6,
        num_heads=4
    )

    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict, strict=True)

    model.to(device)
    model.eval()
    return model, class_names


def predict(image: Image.Image, model: nn.Module, class_names):
    transform = get_transform()
    img = image.convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]

    top_idx = probs.argmax()
    top_class = class_names[top_idx]
    top_conf = float(probs[top_idx])

    # top-5 predictions
    sorted_idx = probs.argsort()[::-1]
    top5 = [(class_names[i], float(probs[i])) for i in sorted_idx[:5]]

    return top_class, top_conf, top5


# ==========================
# STREAMLIT APP
# ==========================

st.set_page_config(
    page_title="Tree Disease Detection (ViT)",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 Tree Disease Detection using Lightweight ViT")
st.write("Upload a tree leaf image to detect its disease class.")

model, class_names = load_model_and_classes()

uploaded = st.file_uploader(
    "Upload a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded is not None:
    image = Image.open(uploaded)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Predict"):
        with st.spinner("Analyzing with ViT model..."):
            pred_class, conf, top5 = predict(image, model, class_names)

        st.success(f"Prediction: **{pred_class}**  (confidence: {conf*100:.2f}%)")

        st.subheader("Top-5 predictions")
        for cls, p in top5:
            st.write(f"- **{cls}** → {p*100:.2f}%")
else:
    st.info("Please upload an image to start.")
