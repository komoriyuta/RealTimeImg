import argparse, time
from pathlib import Path
import cv2, numpy as np
import torch
from PIL import Image
from diffusers import (
    ControlNetModel,
    StableDiffusionControlNetPipeline,
    StableDiffusionControlNetImg2ImgPipeline,
    LCMScheduler,
)
from diffusers.models.attention_processor import AttnProcessor2_0
from contextlib import nullcontext

# =========================
# ユーティリティ
# =========================
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", type=str, default="cinematic photo, moody lighting")
    p.add_argument("--cam", type=int, default=0)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--steps", type=int, default=3)       # 3〜4 を推奨（LCM）
    p.add_argument("--cfg", type=float, default=1.0)     # ≤1.0 でCFG無効（高速・安定）
    p.add_argument("--mode", choices=["txt2img","img2img","realtime"], default="txt2img")
    p.add_argument("--strength", type=float, default=0.6) # img2img/realtimeで使用
    p.add_argument("--feedback", type=float, default=0.5,
                   help="realtime時：前フレーム出力の混合率 [0..1], 0=毎回カメラ優先, 1=前フレーム強め")
    p.add_argument("--auto_strength", action="store_true",
                   help="映像の動きに応じて strength を自動補正（realtime/img2img）")
    p.add_argument("--canny_low", type=int, default=100)
    p.add_argument("--canny_high", type=int, default=200)
    p.add_argument("--camera_width", type=int, default=1280)
    p.add_argument("--camera_height", type=int, default=720)
    p.add_argument("--device", default="cuda")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--enable_safety", action="store_true",
                   help="安全フィルタを有効化（公開環境では推奨）")
    p.add_argument("--infer_every", type=int, default=2, help="Nフレームに1回だけ推論")
    return p.parse_args()

def center_crop_square(img, size):
    h, w = img.shape[:2]
    s = size / min(h, w)
    nh, nw = int(round(h*s)), int(round(w*s))
    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    top, left = max((nh-size)//2, 0), max((nw-size)//2, 0)
    return img[top:top+size, left:left+size]

def bgr_to_pil(img_bgr): return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
def pil_to_bgr(img_pil): return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def clamp_strength(strength: float, steps: int) -> float:
    # LCMの最小理論値は ~1/steps 程度。少なすぎると無効化され破綻。
    return max(strength, 1.0 / max(1, steps) + 1e-6)

def canny_edges(img_bgr, low, high):
    # GPU Canny が使えるなら利用
    try:
        if cv2.cuda.getCudaEnabledDeviceCount() > 0:
            g = cv2.cuda_GpuMat(); g.upload(img_bgr)
            gray = cv2.cuda.cvtColor(g, cv2.COLOR_BGR2GRAY)
            detector = cv2.cuda.createCannyEdgeDetector(low, high)
            edges = detector.detect(gray)
            e = edges.download()
        else:
            raise RuntimeError
    except Exception:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        e = cv2.Canny(gray, low, high)
    edges3 = cv2.cvtColor(e, cv2.COLOR_GRAY2BGR)
    return edges3

def hstack3(a, b, c, H):
    def resize(x): return cv2.resize(x, (H, H), interpolation=cv2.INTER_AREA)
    return cv2.hconcat([resize(a), resize(b), resize(c)])

def estimate_motion(edges_curr, edges_prev):
    """
    簡易な動き量推定：Cannyエッジの絶対差の平均（0..1）
    """
    if edges_prev is None: return 0.0
    diff = cv2.absdiff(edges_curr, edges_prev)
    return float(np.mean(diff)) / 255.0

def auto_strength_from_motion(motion):
    """
    動きが小：元画像を強く保持（strength低め）
    動きが大：元画像の影響を強く（strength高め）
    線形補間 [0.0,0.15]→[0.35,0.75]
    """
    lo_m, hi_m = 0.0, 0.15
    lo_s, hi_s = 0.35, 0.75
    motion = max(lo_m, min(hi_m, motion))
    t = (motion - lo_m) / (hi_m - lo_m + 1e-12)
    return lo_s * (1 - t) + hi_s * t

# =========================
# パイプライン構築
# =========================
def build_pipeline(args):
    # PyTorch 高速化
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    dtype = torch.float16 if (args.fp16 and args.device == "cuda") else torch.float32

    # ControlNet (Canny)
    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/sd-controlnet-canny", torch_dtype=dtype
    )

    base = "runwayml/stable-diffusion-v1-5"
    common = dict(controlnet=controlnet, torch_dtype=dtype)
    if not args.enable_safety:
        common["safety_checker"] = None  # 速度優先（必要に応じて --enable_safety）

    # realtime も Img2Img を使用（初期画像を毎フレーム与える）
    if args.mode in ("img2img", "realtime"):
        pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(base, **common)
    else:
        pipe = StableDiffusionControlNetPipeline.from_pretrained(base, **common)

    pipe = pipe.to(args.device)

    # 可能なら超軽量VAE(TAESD)でデコード高速化
    try:
        from diffusers.models import AutoencoderTiny
        pipe.vae = AutoencoderTiny.from_pretrained("madebyollin/taesd", torch_dtype=dtype).to(args.device)
    except Exception:
        pass  # 使えなければ標準VAEを継続

    # SDPA / channels_last
    pipe.unet.set_attn_processor(AttnProcessor2_0())
    pipe.unet.to(memory_format=torch.channels_last)
    pipe.vae.to(memory_format=torch.channels_last)
    controlnet.to(memory_format=torch.channels_last)

    # LCM LoRA（低ステップ化）
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights("latent-consistency/lcm-lora-sdv1-5")
    pipe.fuse_lora()

    # torch.compile（失敗したら素通し）
    if args.compile:
        try:
            pipe.unet = torch.compile(pipe.unet, mode="reduce-overhead", fullgraph=False)
        except Exception:
            pass

    pipe.set_progress_bar_config(disable=True)
    return pipe

# =========================
# メイン処理
# =========================
def main():
    args = parse_args()
    assert torch.cuda.is_available() or args.device == "cpu"

    pipe = build_pipeline(args)
    device = args.device
    dtype = torch.float16 if (args.fp16 and args.device == "cuda") else torch.float32

    gen = torch.Generator(device=device).manual_seed(42)

    cap = cv2.VideoCapture(args.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)

    out_dir = Path("controlnet_out"); out_dir.mkdir(exist_ok=True)

    steps = int(max(2, args.steps))
    cfg = float(args.cfg)          # ≤1.0 で CFG 無効（single pass, 高速）
    low, high = int(args.canny_low), int(args.canny_high)
    infer_every = max(1, int(args.infer_every))

    last_t, fc, fps = time.time(), 0, 0.0
    last_img = np.zeros((args.size, args.size, 3), np.uint8)

    # 再帰状態
    recurrent_frame = None      # PIL.Image or None
    prev_edges3 = None          # for motion estimation

    print("Controls: [ / ] canny_low/high  |  1/2 steps  |  c cfg toggle  |  ,/. infer_every -/+  |  -/= feedback -/+  |  r reset  |  s save  |  q quit")

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        crop = center_crop_square(frame, args.size)  # BGR, square
        edges3 = canny_edges(crop, low, high)

        do_infer = (frame_idx % infer_every == 0)
        frame_idx += 1

        if do_infer:
            control_pil = Image.fromarray(edges3)  # ControlNet用（RGB相当3ch）
            init_cam_pil = bgr_to_pil(crop)        # カメラ由来の初期画像（PIL）

            # fp16(cast) + no_grad の二段
            amp_ctx = torch.autocast(device_type="cuda", dtype=dtype) if (args.fp16 and device=="cuda") else nullcontext()
            with torch.no_grad():
                with amp_ctx:
                    neg = None if cfg <= 1.0 else ""   # CFG>1 のときのみ negative 指定

                    if args.mode == "txt2img":
                        out = pipe(
                            prompt=args.prompt,
                            negative_prompt=neg,
                            image=control_pil,           # 制御画像（txt2img）
                            num_inference_steps=steps,
                            guidance_scale=cfg,
                            generator=gen,
                        )
                    else:
                        # img2img / realtime 共通
                        if args.auto_strength:
                            motion = estimate_motion(edges3, prev_edges3)
                            strength_eff = clamp_strength(auto_strength_from_motion(motion), steps)
                        else:
                            strength_eff = clamp_strength(args.strength, steps)

                        # --- realtime の肝：前フレーム出力とのブレンドで初期画像を制御 ---
                        if args.mode == "realtime":
                            if recurrent_frame is None:
                                init_for_img2img = init_cam_pil
                            else:
                                # feedback=0→毎回カメラ、1→前フレームを強く保持
                                init_for_img2img = Image.blend(init_cam_pil, recurrent_frame, max(0.0, min(1.0, args.feedback)))
                        else:
                            init_for_img2img = init_cam_pil

                        out = pipe(
                            prompt=args.prompt,
                            negative_prompt=neg,
                            image=init_for_img2img,      # 初期画像（img2img）
                            control_image=control_pil,   # 制御画像（Canny）
                            num_inference_steps=steps,
                            guidance_scale=cfg,          # CFG≤1.0 → single pass
                            strength=strength_eff,
                            generator=gen,
                        )

                    recurrent_frame = out.images[0]  # 次回の初期画像用に保存（PIL）
                    last_img = pil_to_bgr(recurrent_frame)

        # 3面（元/エッジ/生成）を横並び表示
        panel = hstack3(crop, edges3, last_img, H=args.size)
        panel = cv2.resize(
            panel,
            (args.camera_width * 2, args.camera_height),  # 横だけ3倍
            interpolation=cv2.INTER_AREA
        )

        # OSD
        fc += 1; now = time.time()
        if now - last_t >= 0.5:
            fps = fc / (now - last_t); fc = 0; last_t = now
        txt = (f"ControlNet(Canny)+LCM FAST | mode={args.mode} size={args.size} "
               f"steps={steps} cfg={cfg:.1f} canny=[{low},{high}] "
               f"infer_every={infer_every} feedback={args.feedback:.2f} "
               f"auto_str={'on' if args.auto_strength else 'off'} FPS={fps:.1f}")
        cv2.putText(panel, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(panel, txt, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 1, cv2.LINE_AA)

        cv2.imshow("Realtime ControlNet + LCM (FAST) [src | edges | gen]", panel)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        elif k == ord('['):
            low = max(0, low - 5); high = max(low+1, high - 5)
        elif k == ord(']'):
            low = min(255, low + 5); high = min(255, max(low+1, high + 5))
        elif k == ord('1'):
            steps = 3
        elif k == ord('2'):
            steps = 4
        elif k == ord('c'):
            cfg = 1.0 if cfg != 1.0 else 1.5
        elif k == ord(','):
            infer_every = max(1, infer_every - 1)
        elif k == ord('.'):
            infer_every = min(8, infer_every + 1)
        elif k == ord('-'):
            args.feedback = max(0.0, round(args.feedback - 0.05, 2))
        elif k == ord('='):
            args.feedback = min(1.0, round(args.feedback + 0.05, 2))
        elif k == ord('r'):
            recurrent_frame = None
        elif k == ord('s'):
            ts = int(time.time()); cv2.imwrite(str(out_dir / f"cn_fast_{ts}.png"), last_img)

        # 次フレーム用に保存（動き量推定）
        prev_edges3 = edges3

    cap.release(); cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
