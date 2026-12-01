

# Step 3 (part 1). CPU-only setting
# Hide every GPU *before* PyTorch is imported, so the app can only use the CPU.

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""


# Step 2. Import libraries

import time
from hashlib import sha256
from io import BytesIO

import pandas as pd
import streamlit as st
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import models


# Step 1. Page config (title + layout)

st.set_page_config(
    page_title="Image Classification with ResNet-18 | BSD3513 Lab 5",
    page_icon="🖼️",
    layout="wide",
)

st.title("🖼️ Simple Image Classification Web App")
st.write(
    "Using **PyTorch ResNet-18 (pretrained on ImageNet)** + Streamlit. "
    "The model sorts an image into one of ImageNet's 1,000 categories and runs on the **CPU only**."
)


# Step 3 (part 2). CPU device inside PyTorch

DEVICE = torch.device("cpu")
TOP_K = 5  # number of predictions to show (Step 8)



# Step 4 + Step 5. Load ResNet-18, evaluation mode, recommended preprocessing

@st.cache_resource(show_spinner="Loading ResNet-18 pretrained weights...")
def load_model():
    """Load ResNet-18 once (cached) and return the model, its transforms and labels."""
    weights = models.ResNet18_Weights.DEFAULT  # ImageNet-1K weights (IMAGENET1K_V1)
    model = models.resnet18(weights=weights)
    model.to(DEVICE)
    model.eval()  # Step 4: evaluation mode

    # Step 5: the preprocessing recommended for these weights:
    # Resize(256) -> CenterCrop(224) -> ToTensor [0, 1] -> Normalize(ImageNet mean, std)
    preprocess = weights.transforms()
    labels = weights.meta["categories"]  # 1,000 class names, no download needed
    return model, preprocess, labels, weights


model, preprocess, labels, weights = load_model()



# Helper functions

def confidence_level(probability):
    """Turn the top-1 probability (0-1) into a plain-language level."""
    if probability >= 0.70:
        return "🟢 High"
    if probability >= 0.40:
        return "🟡 Moderate"
    return "🔴 Low"


def tensor_to_image(tensor):
    """Undo the normalisation so the 224 x 224 network input can be displayed."""
    mean = torch.tensor(preprocess.mean).view(3, 1, 1)
    std = torch.tensor(preprocess.std).view(3, 1, 1)
    image = (tensor * std + mean).clamp(0, 1)
    return TF.to_pil_image(image)



# Sidebar: robustness test + model info

st.sidebar.header("🧪 Robustness test (optional)")
st.sidebar.caption(
    "Change the image before it is classified to see how the predictions react "
    "to poor image quality. Leave everything off for the normal result."
)
do_gray = st.sidebar.checkbox("Convert to grayscale", value=False)
do_flip = st.sidebar.checkbox("Horizontal flip", value=False)
rotate_angle = st.sidebar.slider("Rotate (degrees)", -180, 180, 0, 15)
brightness = st.sidebar.slider("Brightness (1.0 = original)", 0.1, 2.0, 1.0, 0.1)
blur_sigma = st.sidebar.slider("Gaussian blur (0 = none)", 0.0, 10.0, 0.0, 0.5)

st.sidebar.divider()
st.sidebar.header("ℹ️ About the model")
imagenet = weights.meta.get("_metrics", {}).get("ImageNet-1K", {})
st.sidebar.markdown(
    f"""
- **Model:** ResNet-18 (18 layers, residual connections)
- **Weights:** ImageNet-1K, {len(labels):,} classes
- **Parameters:** {sum(p.numel() for p in model.parameters()):,}
- **ImageNet accuracy:** {imagenet.get('acc@1', 69.758)}% top-1, {imagenet.get('acc@5', 89.078)}% top-5
- **Device:** {DEVICE.type.upper()} only
- **PyTorch:** {torch.__version__}
"""
)
st.sidebar.caption("BSD3513 Lab 5 · SD24075 · Section 01G")


def apply_robustness_test(image):
    """Apply the sidebar options to a PIL image; returns (image, description)."""
    changes = []
    if do_gray:
        image = TF.to_grayscale(image, num_output_channels=3)
        changes.append("grayscale")
    if do_flip:
        image = TF.hflip(image)
        changes.append("flip")
    if rotate_angle != 0:
        image = TF.rotate(image, rotate_angle, expand=True)
        changes.append(f"rotate {rotate_angle}°")
    if brightness != 1.0:
        image = TF.adjust_brightness(image, brightness)
        changes.append(f"brightness x{brightness:.1f}")
    if blur_sigma > 0:
        kernel = int(blur_sigma * 4) // 2 * 2 + 1  # odd kernel size about 4 x sigma
        image = TF.gaussian_blur(image, kernel_size=kernel, sigma=blur_sigma)
        changes.append(f"blur σ={blur_sigma:.1f}")
    return image, (", ".join(changes) if changes else "none (original)")



# Step 6. Upload interface (file upload or webcam photo)

image_source = st.radio(
    "Choose an image source",
    ["Upload an image", "Take a webcam photo"],
    horizontal=True,
)

if image_source == "Upload an image":
    image_data = st.file_uploader("Upload an image (jpg/png)", type=["jpg", "jpeg", "png"])
    image_name = image_data.name if image_data is not None else None
else:
    image_data = st.camera_input("Take a photo")
    image_name = "webcam photo"

if image_data is None:
    st.info("👆 Please upload an image or take a webcam photo to start.")
    st.stop()

image_bytes = image_data.getvalue()
try:
    original_image = Image.open(BytesIO(image_bytes))
    original_image = ImageOps.exif_transpose(original_image).convert("RGB")  # fix phone rotation, force RGB
except (UnidentifiedImageError, OSError) as exc:
    st.error(f"Could not read this image: {exc}")
    st.stop()

test_image, change_text = apply_robustness_test(original_image)


# Step 7. Convert to tensor + inference without gradient computation

input_tensor = preprocess(test_image)  # shape: [3, 224, 224]
input_batch = input_tensor.unsqueeze(0).to(DEVICE)  # shape: [1, 3, 224, 224]

start = time.perf_counter()
with torch.no_grad():  # no gradients: prediction only, faster and uses less memory
    outputs = model(input_batch)  # shape: [1, 1000] raw scores (logits)
inference_ms = (time.perf_counter() - start) * 1000


# Step 8. Softmax + top-5 predictions

probabilities = F.softmax(outputs[0], dim=0)  # 1,000 probabilities that sum to 1
top5_prob, top5_catid = torch.topk(probabilities, TOP_K)

df = pd.DataFrame(
    {
        "Rank": range(1, TOP_K + 1),
        "Label": [labels[idx] for idx in top5_catid.tolist()],
        "Probability (%)": [round(p * 100, 2) for p in top5_prob.tolist()],
    }
)
top1_label = df.loc[0, "Label"]
top1_prob = df.loc[0, "Probability (%)"]


# Display: image(s) on the left, predictions on the right

left, right = st.columns([1, 1.3])

with left:
    st.subheader("📷 Image")
    if change_text.startswith("none"):
        st.image(original_image, caption=f"Uploaded image: {image_name}", width="stretch")
    else:
        tab_test, tab_original = st.tabs(["Tested image", "Original image"])
        with tab_test:
            st.image(test_image, caption=f"After robustness test: {change_text}", width="stretch")
        with tab_original:
            st.image(original_image, caption=f"Original: {image_name}", width="stretch")

with right:
    st.subheader("🔍 Top-5 Predictions")
    m1, m2, m3 = st.columns(3)
    m1.metric("Top prediction", top1_label)
    m2.metric("Probability", f"{top1_prob:.2f}%")
    m3.metric("Confidence", confidence_level(top1_prob / 100))

    st.dataframe(
        df,
        hide_index=True,
        width="stretch",
        column_config={
            "Probability (%)": st.column_config.ProgressColumn(
                "Probability (%)", format="%.2f%%", min_value=0, max_value=100
            )
        },
    )


    # Step 9. Bar chart of the top-5 probabilities
    # (rank number in front of each label keeps the bars in rank order)

    st.write("### 📊 Prediction Probabilities")
    chart_df = pd.DataFrame(
        {
            "Label": [f"{r}. {name}" for r, name in zip(df["Rank"], df["Label"])],
            "Probability (%)": df["Probability (%)"],
        }
    )
    st.bar_chart(chart_df, x="Label", y="Probability (%)", horizontal=True)
    st.caption(
        f"Top-5 total: {df['Probability (%)'].sum():.2f}% · "
        f"Inference time: {inference_ms:.1f} ms on CPU · Image changes: {change_text}"
    )


# Process path: what happens to the image at each step (tensor shapes)

with st.expander("🔀 Process path for this image (tensor shapes)"):
    p1, p2 = st.columns([1, 2])
    with p1:
        st.image(tensor_to_image(input_tensor), caption="What the model sees (224 x 224)", width=224)
    with p2:
        st.markdown(
            f"""
| Step | Output |
|---|---|
| 1. Upload & decode (PIL, RGB) | {original_image.width} x {original_image.height} pixels, values 0-255 |
| 2. Robustness test | {change_text} |
| 3. Resize 256 + centre crop 224 | 224 x 224 x 3 pixels |
| 4. ToTensor + Normalize | `{tuple(input_tensor.shape)}` (C, H, W), values standardised |
| 5. Add batch dimension | `{tuple(input_batch.shape)}` on {DEVICE.type.upper()} |
| 6. ResNet-18 forward pass, `torch.no_grad()` | logits `{tuple(outputs.shape)}` in {inference_ms:.1f} ms |
| 7. Softmax | 1,000 probabilities, sum = {probabilities.sum().item():.4f} |
| 8. Top-5 | {top1_label} ({top1_prob:.2f}%) is the top prediction |
"""
        )


# Step 10. Test history: keep one row per image + setting, for the report discussion

if "history" not in st.session_state:
    st.session_state["history"] = []
    st.session_state["seen"] = set()

run_key = sha256(image_bytes).hexdigest() + change_text
if run_key not in st.session_state["seen"]:
    st.session_state["seen"].add(run_key)
    st.session_state["history"].append(
        {
            "Image": image_name,
            "Image changes": change_text,
            "Top-1 label": top1_label,
            "Top-1 (%)": top1_prob,
            "Confidence": confidence_level(top1_prob / 100),
            "Other top-5 labels": ", ".join(df["Label"].iloc[1:]),
            "Inference (ms)": round(inference_ms, 1),
        }
    )

st.divider()
st.subheader("🗂️ Test history")
st.caption("Every image (and robustness setting) you test in this session is added here.")
history_df = pd.DataFrame(st.session_state["history"])
st.dataframe(history_df, hide_index=True, width="stretch")

h1, h2 = st.columns(2)
h1.download_button(
    "⬇️ Download history as CSV",
    history_df.to_csv(index=False).encode("utf-8"),
    file_name="SD24075_Lab5_test_results.csv",
    mime="text/csv",
)
if h2.button("🗑️ Clear history"):
    st.session_state["history"] = []
    st.session_state["seen"] = set()
    st.rerun()