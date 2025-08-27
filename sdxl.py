import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from diffusers import StableDiffusionImg2ImgPipeline, AutoencoderKL
from diffusers.models.attention_processor import AttnProcessor2_0
# ...



def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", type=str, default="cinematic, high detail, moody lighting")
    p.add_argument("--negative", type=str, default="")
    p.add_argument("--cam", type=int, default=0, help="OpenCV camera index")
    p.add_argument("--size", type=int, default=512, help="inference resolution (square)")
    p.add_argument("--strength", type=float, default=0.6, help="denoise strength 0..1")
    p.add_argument("--steps", type=int, default=1, help="num_inference_steps (SDXSは1推奨)")
    p.add_argument("--cfg", type=float, default=0.0, help="guidance_scale (SDXSは0推奨)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--vae", choices=["tiny", "large"], default="tiny",
                  help="tiny=TAESD(高速), large=AutoencoderKL(画質)")
    p.add_argument("--camera_width", type=int, default=1280)
    p.add_argument("--camera_height", type=int, default=720)
    return p.parse_args()

def center_crop_square(img: np.ndarray, size: int) -> np.ndarray:
    """Resize short side to size, then center-crop to (size,size)."""
    h, w = img.shape[:2]
    scale = size / min(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    top = max((nh - size) // 2, 0)
    left = max((nw - size) // 2, 0)
    img = img[top:top + size, left:left + size]
    return img

def to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

def to_bgr(pil: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def clamp_strength(strength: float, steps: int) -> float:
    # 少なくとも1ステップは必ず回す
    min_strength = 1.0 / max(1, steps)
    # 浮動小数点誤差でギリギリ0ステップにならないようごく小さく上乗せ
    return max(strength, min_strength )

def main():
    args = parse_args()
    assert torch.cuda.is_available() or args.device == "cpu", "CUDA GPU を推奨します。"

    dtype = torch.float16 if args.fp16 and args.device == "cuda" else torch.float32

    # --- Load SDXS (IDKiro/sdxs-512-0.9) ---
    repo = "IDKiro/sdxs-512-0.9"
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        repo,
        torch_dtype=dtype
    ).to(args.device)

    # 画質重視なら大きいVAEに差し替え（速度は低下）
    if args.vae == "large":
        try:
            # subfolderにvae_largeがある。fp16でも画質が安定しやすい
            pipe.vae = AutoencoderKL.from_pretrained(
                repo, subfolder="vae_large", torch_dtype=dtype
            ).to(args.device)
        except Exception:
            # 一部バージョンでは subfolder 指定が効かないためフォールバック
            pipe.vae = AutoencoderKL.from_pretrained(
                "IDKiro/sdxs-512-0.9/vae_large", torch_dtype=dtype
            ).to(args.device)

    # メモリアテンション（入っていれば有効化）
    try:
        pipe.enable_xformers_memory_efficient_attention()
    except Exception:
        pass
    pipe.unet.set_attn_processor(AttnProcessor2_0())
    pipe.enable_attention_slicing()

    pipe.safety_checker = None  # 速度最優先（必要なら外してください）
    pipe.enable_attention_slicing()  # VRAM節約

    gen = torch.Generator(device=args.device)
    if args.seed is not None:
        gen = gen.manual_seed(args.seed)

    # --- OpenCV ---
    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)

    out_dir = Path("sdxs_out")
    out_dir.mkdir(exist_ok=True)

    strength = float(args.strength)
    steps = int(max(1, args.steps))
    cfg = float(args.cfg)

    last_t = time.time()
    frame_count = 0
    fps = 0.0

    print("Controls: [ / ] strength  |  1/2 steps  |  c cfg toggle  |  s save  |  q quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # 前処理：正方 512 へ（RGB→PIL）
        crop = center_crop_square(frame, args.size)
        pil_in = to_pil(crop)
        strength_eff = clamp_strength(strength, steps)
        # 推論
        with torch.inference_mode():
            image = pipe(
                prompt=args.prompt,
                negative_prompt=args.negative if args.negative else None,
                image=pil_in,
                strength=strength_eff,                 # 変化量
                num_inference_steps=steps,         # SDXSは1が基本
                guidance_scale=cfg,                # SDXSは0が基本
                generator=gen
            ).images[0]

        bgr = to_bgr(image)
        # 表示用にカメラ解像度へレターボックス
        disp = cv2.resize(bgr, (args.camera_width, args.camera_height), interpolation=cv2.INTER_AREA)

        # FPS 計測
        frame_count += 1
        now = time.time()
        if now - last_t >= 0.5:
            fps = frame_count / (now - last_t)
            frame_count = 0
            last_t = now

        # OSD
        txt = f"SDXS img2img | size={args.size} | strength={strength:.2f} | steps={steps} | cfg={cfg:.2f} | FPS={fps:.1f}"
        cv2.putText(disp, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(disp, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("SDXS Realtime Img2Img", disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('['):
            strength = max(0.0, strength - 0.05)
        elif key == ord(']'):
            strength = min(1.0, strength + 0.05)
        elif key == ord('1'):
            steps = 1
        elif key == ord('2'):
            steps = 2  # デバッグ用（基本は1）
        elif key == ord('c'):
            cfg = 0.0 if cfg != 0.0 else 1.0
        elif key == ord('s'):
            ts = int(time.time())
            out_path = out_dir / f"sdxs_{ts}.png"
            cv2.imwrite(str(out_path), bgr)
            print(f"saved: {out_path}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
