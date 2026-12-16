import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from transformers import CLIPModel, CLIPProcessor


# replace these placeholders with your own paths
CLIP_MODEL_PATH = "path/to/clip-vit-large-patch14"
NORMAL_IMAGE_DIR = "path/to/normal_images"
AE_CKPT_PATH = "checkpoints/autoencoder.pth"
GRADIENTS_SAVE_PATH = "checkpoints/normal_gradients.pt"
PROTOTYPES_SAVE_PATH = "checkpoints/prototypes.pt"
TSNE_FIG_PATH = "figures/tsne_normal_gradients.png"

# which hidden layer of the CLIP vision encoder to take
FEATURE_LAYER = 24
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")


class Net(nn.Module):
    """Simple bottleneck autoencoder."""

    def __init__(self, input_dim=1024, hidden_dim=512, bottleneck_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def list_images(root):
    paths = []
    for dirpath, _, filenames in os.walk(root):
        for name in sorted(filenames):
            if name.lower().endswith(IMAGE_EXTS):
                paths.append(os.path.join(dirpath, name))
    return paths


def load_clip(model_path, device):
    clip_model = CLIPModel.from_pretrained(model_path).to(device)
    clip_model.eval()
    processor = CLIPProcessor.from_pretrained(model_path)
    return clip_model, processor


@torch.no_grad()
def extract_patch_tokens(clip_model, processor, image, layer, device):
    # drop the cls token and keep the patch tokens
    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)
    outputs = clip_model.vision_model(pixel_values=pixel_values, output_hidden_states=True)
    tokens = outputs.hidden_states[layer][:, 1:, :]
    return tokens.squeeze(0).float()


@torch.no_grad()
def extract_image_feature(clip_model, processor, image, layer, device):
    # mean pooling over patch tokens
    tokens = extract_patch_tokens(clip_model, processor, image, layer, device)
    return tokens.mean(dim=0)


def build_feature_matrix(image_paths, clip_model, processor, layer, device):
    feats = []
    for i, path in enumerate(image_paths):
        img = Image.open(path).convert("RGB")
        feats.append(extract_image_feature(clip_model, processor, img, layer, device).cpu())
        if (i + 1) % 50 == 0:
            print(f"extracted {i + 1}/{len(image_paths)}")
    return torch.stack(feats)


def save_autoencoder(model, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "input_dim": model.encoder[0].in_features,
                "hidden_dim": model.encoder[0].out_features,
                "bottleneck_dim": model.encoder[2].out_features,
            },
        },
        path,
    )


def load_autoencoder(path, device):
    ckpt = torch.load(path, map_location=device)
    model = Net(**ckpt["model_config"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    return model


def train_autoencoder(features, epochs=40, batch_size=8, lr=1e-4, save_path=None, device=None):
    features = features.float()
    dim = features.shape[1]
    model = Net(input_dim=dim, hidden_dim=dim // 2, bottleneck_dim=dim // 4).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(features)
    num_batches = (n + batch_size - 1) // batch_size

    for epoch in range(epochs):
        order = torch.randperm(n)
        total_loss = 0.0
        for start in range(0, n, batch_size):
            batch = features[order[start:start + batch_size]].to(device)
            reconstructed = model(batch)
            loss = F.mse_loss(reconstructed, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if save_path is not None:
            save_autoencoder(model, save_path)
        print(f"epoch {epoch + 1}/{epochs} loss {total_loss / num_batches:.6f}")

    return model


def compute_normal_gradients(image_paths, autoencoder, clip_model, processor, layer, device):
    # gradient of the reconstruction loss w.r.t. the image feature
    grads = []
    lae_values = []
    for i, path in enumerate(image_paths):
        img = Image.open(path).convert("RGB")
        feature = extract_image_feature(clip_model, processor, img, layer, device).to(device)
        x = feature.clone().detach().requires_grad_(True)
        reconstructed = autoencoder(x)
        loss = F.mse_loss(reconstructed, x)
        loss.backward()
        grad = x.grad.detach().clone()
        grad = grad / (grad.norm() + 1e-8)
        grads.append(grad.cpu())
        lae_values.append(loss.item())
        if (i + 1) % 50 == 0:
            print(f"gradients {i + 1}/{len(image_paths)}")
    return torch.stack(grads), torch.tensor(lae_values)


def visualize_manifold(gradients, save_path=None, num_clusters=16):
    grads = gradients.cpu().numpy()
    grads = grads / (np.linalg.norm(grads, axis=1, keepdims=True) + 1e-8)

    # reduce dimension before t-SNE to speed it up
    pca = PCA(n_components=min(50, grads.shape[1]), random_state=42)
    grads_pca = pca.fit_transform(grads)

    perplexity = max(2, min(30, len(grads) - 1))
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        max_iter=1000,
        random_state=42,
        init="pca",
    )
    grads_2d = tsne.fit_transform(grads_pca)

    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(grads)
    prototypes = kmeans.cluster_centers_
    prototypes = prototypes / (np.linalg.norm(prototypes, axis=1, keepdims=True) + 1e-8)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    axes[0].scatter(grads_2d[:, 0], grads_2d[:, 1], s=8, alpha=0.6)
    axes[0].set_title("t-SNE of normal gradients")
    axes[0].set_xlabel("dim 1")
    axes[0].set_ylabel("dim 2")

    scatter = axes[1].scatter(
        grads_2d[:, 0], grads_2d[:, 1], s=8, alpha=0.6, c=labels, cmap="tab20"
    )
    axes[1].set_title(f"t-SNE colored by k-means (k={num_clusters})")
    axes[1].set_xlabel("dim 1")
    axes[1].set_ylabel("dim 2")
    plt.colorbar(scatter, ax=axes[1], label="cluster")

    plt.tight_layout()
    if save_path is not None:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.show()

    return prototypes


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    clip_model, processor = load_clip(CLIP_MODEL_PATH, device)

    image_paths = list_images(NORMAL_IMAGE_DIR)
    print(f"found {len(image_paths)} normal images")

    features = build_feature_matrix(image_paths, clip_model, processor, FEATURE_LAYER, device)
    print(f"feature shape {tuple(features.shape)}")

    autoencoder = train_autoencoder(features, save_path=AE_CKPT_PATH, device=device)

    gradients, lae_values = compute_normal_gradients(
        image_paths, autoencoder, clip_model, processor, FEATURE_LAYER, device
    )
    print(f"gradient shape {tuple(gradients.shape)}")
    print(f"mean lae {lae_values.mean().item():.6f}")

    os.makedirs(os.path.dirname(GRADIENTS_SAVE_PATH) or ".", exist_ok=True)
    torch.save(
        {"gradients": gradients, "lae_values": lae_values, "layer": FEATURE_LAYER},
        GRADIENTS_SAVE_PATH,
    )

    prototypes = visualize_manifold(gradients, save_path=TSNE_FIG_PATH)

    os.makedirs(os.path.dirname(PROTOTYPES_SAVE_PATH) or ".", exist_ok=True)
    torch.save(torch.from_numpy(prototypes).float(), PROTOTYPES_SAVE_PATH)


if __name__ == "__main__":
    main()
