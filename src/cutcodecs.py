"""Codecs for each cut point. Every encoder returns (payload_bytes, reconstructed)."""
import lzma, os, shutil, subprocess, tempfile, numpy as np, cv2, torch

FF = shutil.which("ffmpeg") or "/usr/local/bin/ffmpeg"  # needs libx265


# ---------------- pixel level ----------------
def resize_long(bgr, long_side):
    h, w = bgr.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return bgr, 1.0
    return cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), s


def jpeg(bgr, q):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return len(buf), cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _x265_still(frame, pix_in, pix_enc, extra):
    """Encode one raw frame with x265 (intra) and decode it back."""
    h, w = frame.shape[:2]
    with tempfile.TemporaryDirectory() as d:
        raw, bs, dec = f"{d}/in.raw", f"{d}/o.hevc", f"{d}/dec.raw"
        frame.tofile(raw)
        subprocess.run([FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix_in, "-s", f"{w}x{h}",
                        "-i", raw, "-c:v", "libx265", "-pix_fmt", pix_enc, "-preset", "medium",
                        "-x265-params", f"log-level=error:{extra}", "-frames:v", "1", bs], check=True)
        n = os.path.getsize(bs)
        subprocess.run([FF, "-loglevel", "error", "-y", "-i", bs, "-f", "rawvideo", "-pix_fmt", pix_in, dec], check=True)
        out = np.fromfile(dec, dtype=np.uint8).reshape(frame.shape)
    return n, out


def hevc(bgr, crf):
    h, w = bgr.shape[:2]
    bgr = bgr[: h - h % 2, : w - w % 2].copy()
    return _x265_still(bgr, "bgr24", "yuv420p", f"crf={crf}")


# ---------------- feature level ----------------
def quant_lzma(x, bits):
    """Per-channel min/max uniform quantisation + LZMA entropy coding (lossless stage)."""
    a = x[0].numpy()                                  # C,H,W
    C = a.shape[0]
    mn = a.reshape(C, -1).min(1)[:, None, None]; mx = a.reshape(C, -1).max(1)[:, None, None]
    L = 2 ** bits - 1
    q = np.round((a - mn) / np.maximum(mx - mn, 1e-6) * L).astype(np.uint8)
    if bits <= 4:  # pack two/four symbols per byte before entropy coding
        per = 8 // bits
        flat = q.reshape(-1); pad = (-len(flat)) % per
        flat = np.concatenate([flat, np.zeros(pad, np.uint8)]).reshape(-1, per)
        packed = np.zeros(len(flat), np.uint8)
        for k in range(per):
            packed |= (flat[:, k] << (bits * k)).astype(np.uint8)
        payload = packed.tobytes()
    else:
        payload = q.tobytes()
    n = len(lzma.compress(payload, preset=6)) + C * 4 + 8   # + fp16 min/max side info + header
    rec = q.astype(np.float32) / L * (mx - mn) + mn
    return n, torch.from_numpy(rec).unsqueeze(0)


class PCA:
    """Channel-wise linear reduction fitted on calibration images (stands in for the
    learned feature-reduction stage of FCM-style codecs)."""
    def __init__(self, feats, k):
        X = np.concatenate([f[0].numpy().reshape(f.shape[1], -1).T for f in feats])
        self.mu = X.mean(0)
        _, _, Vt = np.linalg.svd(X - self.mu, full_matrices=False)
        self.W = Vt[:k]                              # k x C
        self.k = k

    def encode_decode(self, x, qp):
        a = x[0].numpy(); C, H, W = a.shape
        z = (self.W @ (a.reshape(C, -1).T - self.mu).T)  # k x HW
        mn = z.min(1, keepdims=True); mx = z.max(1, keepdims=True)
        q = np.round((z - mn) / np.maximum(mx - mn, 1e-6) * 255).astype(np.uint8).reshape(self.k, H, W)
        # tile the k channels into one grey mosaic and code it with HEVC (FCM-style inner codec)
        cols = int(np.ceil(np.sqrt(self.k))); rows = int(np.ceil(self.k / cols))
        mos = np.zeros((rows * H, cols * W), np.uint8)
        for i in range(self.k):
            r, c = divmod(i, cols); mos[r * H:(r + 1) * H, c * W:(c + 1) * W] = q[i]
        ph, pw = (-mos.shape[0]) % 8, (-mos.shape[1]) % 8
        mos = np.pad(mos, ((0, ph), (0, pw)), mode="edge")
        n, dec = _x265_still(mos, "gray", "gray", f"qp={qp}")
        dq = np.stack([dec[(i // cols) * H:(i // cols + 1) * H, (i % cols) * W:(i % cols + 1) * W] for i in range(self.k)])
        zr = dq.reshape(self.k, -1).astype(np.float32) / 255 * (mx - mn) + mn
        rec = (self.W.T @ zr).T + self.mu
        n += self.k * 4 + 8
        return n, torch.from_numpy(rec.T.reshape(C, H, W).astype(np.float32)).unsqueeze(0)


# ---------------- decision level ----------------
def decision_bytes(n_det):
    # per detection: class 4b + confidence 4b + 4 coords x 12b = 56 bits = 7 bytes; 4-byte header
    return 4 + 7 * n_det
