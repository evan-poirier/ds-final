"""Streamlit frontend: random Montana NAIP chip → RSAM-Seg building mask.

Run:
    streamlit run frontend/app.py

Sidebar lets you point at a specific checkpoint/config, tweak threshold, etc.
"""
import os
import random
import sys

import numpy as np
import planetary_computer as pc
import rasterio
import streamlit as st
import torch
import yaml
from PIL import Image
from pystac_client import Client
from rasterio.windows import Window, bounds as win_bounds
from torchvision import transforms

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, "RSAM-Seg-main"))

import models  # noqa: E402  registers 'sam'

# Montana state bbox (approx)
MT_BBOX = (-116.05, 44.36, -104.04, 49.00)
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
TILE = 1024
MAX_RETRIES = 15


@st.cache_resource(show_spinner=False)
def load_model(config_path: str, checkpoint_path: str):
    with open(config_path) as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.make(cfg["model"]).to(device)
    model.device = device
    sd = torch.load(checkpoint_path, map_location=device)
    if any(k.startswith("module.") for k in sd):
        sd = {k[len("module."):]: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.eval()
    return model, cfg, device, len(missing), len(unexpected)


@st.cache_resource(show_spinner=False)
def stac_client():
    return Client.open(STAC_URL)


def fetch_random_chip(seed: int | None = None):
    """Pick a random point in MT, find a NAIP item, pull a random 1024² window."""
    rng = random.Random(seed)
    catalog = stac_client()
    last_err = None
    for _ in range(MAX_RETRIES):
        lon = rng.uniform(MT_BBOX[0], MT_BBOX[2])
        lat = rng.uniform(MT_BBOX[1], MT_BBOX[3])
        try:
            search = catalog.search(
                collections=["naip"],
                intersects={"type": "Point", "coordinates": [lon, lat]},
                datetime="2018/2024",
            )
            items = list(search.items())
        except Exception as e:
            last_err = e
            continue
        if not items:
            continue
        item = pc.sign(items[0])
        url = item.assets["image"].href
        try:
            with rasterio.open(url) as src:
                if src.width < TILE or src.height < TILE:
                    continue
                col = rng.randint(0, src.width - TILE)
                row = rng.randint(0, src.height - TILE)
                win = Window(col, row, TILE, TILE)
                data = src.read([1, 2, 3], window=win)
                w_bounds = win_bounds(win, src.transform)
                src_crs = src.crs
        except Exception as e:
            last_err = e
            continue
        rgb = np.transpose(data, (1, 2, 0))
        return rgb, {
            "item_id": items[0].id,
            "date": str(items[0].datetime.date()),
            "lat": lat,
            "lon": lon,
            "win_bounds": w_bounds,
            "src_crs": str(src_crs),
        }
    raise RuntimeError(f"gave up after {MAX_RETRIES} tries (last err: {last_err})")


def predict(model, device, img_rgb, inp_size, threshold, use_fp16):
    pil = Image.fromarray(img_rgb)
    tf = transforms.Compose([
        transforms.Resize((inp_size, inp_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    x = tf(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        if use_fp16 and device.type == "cuda":
            with torch.cuda.amp.autocast(dtype=torch.float16):
                logits = model.infer(x)
        else:
            logits = model.infer(x)
        prob = torch.sigmoid(logits.float()).squeeze().cpu().numpy()
    mask = (prob >= threshold).astype(np.uint8) * 255
    return prob, mask


def overlay(img_rgb, mask):
    out = img_rgb.astype(np.float32)
    red = np.zeros_like(out)
    red[..., 0] = 255.0
    alpha = (mask > 0)[..., None].astype(np.float32) * 0.45
    out = out * (1 - alpha) + red * alpha
    return out.astype(np.uint8)


def main():
    st.set_page_config(page_title="Building Segmentation Model", layout="wide")
    st.title("Segment a random tile in Montana")

    with st.sidebar:
        st.header("Model")
        default_ckpt = os.path.join(
            REPO_ROOT, "RSAM-Seg-main", "save", "_buildings-mt", "model_epoch_best.pth"
        )
        if not os.path.exists(default_ckpt):
            alt = default_ckpt.replace("model_epoch_best", "model_epoch_last")
            if os.path.exists(alt):
                default_ckpt = alt
        checkpoint = st.text_input("Checkpoint", value=default_ckpt)
        config = st.text_input("Config", value=os.path.join(
            REPO_ROOT, "RSAM-Seg-main", "configs", "buildings-mt.yaml"
        ))
        threshold = st.slider("Threshold", 0.0, 1.0, 0.5, 0.05)
        use_fp16 = st.checkbox("fp16 autocast (CUDA)", value=True)
        seed_text = st.text_input("Random seed (blank = random)", value="")

    if not os.path.exists(checkpoint):
        st.error(f"Checkpoint not found:\n`{checkpoint}`\n\n"
                 "Train the model first (see colab/train_colab.ipynb).")
        st.stop()

    try:
        model, cfg, device, n_missing, n_unexpected = load_model(config, checkpoint)
    except Exception as e:
        st.exception(e)
        st.stop()
    st.caption(
        f"Loaded `{os.path.basename(checkpoint)}` on **{device}**  ·  "
        f"missing keys: {n_missing}  ·  unexpected keys: {n_unexpected}"
    )

    if st.button("Fetch random MT NAIP chip + predict", type="primary"):
        seed = int(seed_text) if seed_text.strip().isdigit() else None
        with st.spinner("Sampling a random NAIP tile in Montana..."):
            try:
                img, meta = fetch_random_chip(seed=seed)
            except Exception as e:
                st.exception(e)
                st.stop()

        with st.spinner("Running model..."):
            prob, mask = predict(
                model, device, img,
                cfg["model"]["args"]["inp_size"],
                threshold, use_fp16,
            )

        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("NAIP RGB")
            st.image(img, use_container_width=True)
        with c2:
            st.subheader("Predicted mask")
            st.image(mask, use_container_width=True)
        with c3:
            st.subheader("Overlay")
            st.image(overlay(img, mask), use_container_width=True)

        cov = (mask > 0).mean() * 100
        st.markdown(
            f"**Item:** `{meta['item_id']}`  \n"
            f"**Date:** {meta['date']}  \n"
            f"**Random point:** {meta['lat']:.4f}, {meta['lon']:.4f}  \n"
            f"**NAIP CRS:** {meta['src_crs']}  \n"
            f"**Predicted building coverage:** {cov:.2f}%"
        )

        with st.expander("Raw probability map"):
            st.image((prob * 255).astype(np.uint8), use_container_width=True)


if __name__ == "__main__":
    main()
