"""
src/dashboard.py
Single-screen "Full Analysis" mission-control dashboard, rendered as self-contained HTML.
Every value shown is computed from actual inputs; unavailable entries display "Not available".
"""

import base64
import html
import io
import math

import numpy as np
from PIL import Image

PRIMARY, NAVY, MINT, AMBER, RED, SUCCESS = "#087F8C", "#142C3E", "#DDF3EE", "#D69A32", "#D9534F", "#16865D"


def _u8(image):
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        if arr.max() <= 1.0:
            arr = arr * 255
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return arr[..., :3]


def _uri(image):
    buf = io.BytesIO()
    Image.fromarray(_u8(image)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _fit_mask(mask, shape):
    m = (np.squeeze(np.asarray(mask)) > 0).astype(np.uint8) * 255
    return np.array(Image.fromarray(m).resize((shape[1], shape[0]), Image.NEAREST)) > 0


def _mask_rgba_uri(m):
    rgba = np.zeros((m.shape[0], m.shape[1], 4), dtype=np.uint8)
    rgba[m, 0] = 8
    rgba[m, 1] = 127
    rgba[m, 2] = 140
    rgba[m, 3] = 210
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _ring(value, label, color):
    c = 2 * math.pi * 42
    val = max(0.0, min(1.0, float(value)))
    return f"""<div class="ring"><svg viewBox="0 0 100 100">
<circle cx="50" cy="50" r="42" fill="none" stroke="#E5ECEB" stroke-width="8"/>
<circle cx="50" cy="50" r="42" fill="none" stroke="{color}" stroke-width="8"
 stroke-dasharray="{c * val:.1f} {c:.1f}" transform="rotate(-90 50 50)"/>
<text x="50" y="57" text-anchor="middle">{val * 100:.0f}%</text></svg>
<span>{html.escape(label)}</span></div>"""


def _bar(name, value):
    pct = max(0.0, min(1.0, float(value))) * 100
    return f"""<div class="bar"><span>{html.escape(name)}</span>
<div class="track"><i style="width:{pct:.1f}%"></i></div><b>{pct:.1f}%</b></div>"""


def _radar(axes):
    n = len(axes)

    def point(i, r):
        a = -math.pi / 2 + 2 * math.pi * i / n
        return 175 + r * math.cos(a), 112 + r * math.sin(a)

    def poly(radii):
        return " ".join(f"{x:.1f},{y:.1f}" for x, y in (point(i, r) for i, r in enumerate(radii)))

    grid = "".join(
        f'<polygon points="{poly([70 * k] * n)}" fill="none" stroke="#DCE7E5"/>' for k in (0.33, 0.66, 1)
    )
    labels = ""
    for i, (name, v) in enumerate(axes):
        x, y = point(i, 90)
        anchor = "middle" if abs(x - 175) < 12 else ("start" if x > 175 else "end")
        labels += (
            f'<text x="{x:.0f}" y="{y:.0f}" text-anchor="{anchor}" class="v">{v * 100:.0f}%</text>'
            f'<text x="{x:.0f}" y="{y + 14:.0f}" text-anchor="{anchor}" class="k">{html.escape(name)}</text>'
        )
    shape = poly([70 * max(0.0, min(1.0, float(v))) for _, v in axes])
    return (
        f'<svg viewBox="-20 0 390 232" class="radar">{grid}'
        f'<polygon points="{shape}" fill="rgba(8,127,140,0.18)" stroke="{PRIMARY}" stroke-width="2"/>'
        f'{labels}</svg>'
    )


def _histogram(gray, m):
    def bars(values, color, opacity):
        if values.size == 0:
            return ""
        h, _ = np.histogram(values, bins=64, range=(8, 256))
        h = np.sqrt(h / max(h.max(), 1))
        return "".join(
            f'<rect x="{i * 10}" y="{76 - v * 72:.1f}" width="7" height="{v * 72:.1f}" '
            f'fill="{color}" opacity="{opacity}"/>' for i, v in enumerate(h)
        )

    region = bars(gray[m], AMBER, 0.85) if (m is not None and m.any()) else ""
    return (
        f'<svg viewBox="0 0 640 76" preserveAspectRatio="none" class="hist">'
        f'{bars(gray, PRIMARY, 0.55)}{region}</svg>'
    )


def build_dashboard(*, filename, image, clahe=None, mask=None, prob_map=None, gradcam=None,
                    probabilities, predicted, confidence, margin, entropy, calibrated,
                    headline, state_color, reasons, ood_flags=()):
    base = _u8(image)
    gray = base.mean(axis=2)
    m = _fit_mask(mask, gray.shape) if mask is not None else None

    base_uri = _uri(base)
    clahe_uri = _uri(clahe) if clahe is not None else None
    mask_uri = _mask_rgba_uri(m) if m is not None else None
    cam_uri = _uri(gradcam) if gradcam is not None else None

    default_mode = "mask" if mask_uri else "scan"
    mode_buttons = [('scan', 'Scan', True)]
    mode_buttons.append(('clahe', 'CLAHE', clahe_uri is not None))
    mode_buttons.append(('mask', 'Mask', mask_uri is not None))
    mode_buttons.append(('cam', 'Grad-CAM', cam_uri is not None))

    btn_html = "".join(
        f'<button type="button" data-mode="{key}" {"disabled" if not avail else ""} '
        f'title="{"Available" if avail else "Not available"}">{html.escape(label)}</button>'
        for key, label, avail in mode_buttons
    )

    rows, certainty = [], None
    if m is None:
        rows.append(("Segmentation", "Not available"))
    elif not m.any():
        rows.append(("Predicted region", "Empty mask (0 px)"))
        rows.append(("Note", "Does not prove Healthy Brain"))
    else:
        ys, xs = np.nonzero(m)
        rows += [
            ("Area", f"{int(m.sum()):,} px"),
            ("Share of slice", f"{m.mean() * 100:.2f}%"),
            ("Bounding box", f"{np.ptp(xs) + 1} × {np.ptp(ys) + 1} px"),
            ("Centre (x, y)", f"{xs.mean():.0f}, {ys.mean():.0f}"),
            ("Intensity inside", f"{gray[m].mean():.1f}"),
            ("Intensity outside", f"{gray[~m].mean():.1f}" if (~m).any() else "Not available"),
        ]
        if prob_map is not None:
            p = np.squeeze(np.asarray(prob_map, dtype=np.float32))
            raw = np.squeeze(np.asarray(mask)) > 0
            if p.shape == raw.shape and raw.any():
                certainty = float(p[raw].mean())
                rows.append(("Mean mask prob.", f"{certainty * 100:.1f}%"))

    axes = [("CONFIDENCE", confidence), ("MARGIN", margin), ("SHARPNESS", 1 - entropy)]
    if certainty is not None:
        axes.append(("MASK PROB", certainty))

    probs = "".join(_bar(k, float(v)) for k, v in sorted(probabilities.items(), key=lambda kv: -kv[1]))
    table = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(v)}</td></tr>" for k, v in rows)
    why = "".join(f"<li>{html.escape(str(r))}</li>" for r in reasons)
    flags = html.escape(", ".join(ood_flags)) if ood_flags else "No anomalies flagged"

    return f"""<!doctype html><meta charset="utf-8">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600&family=Space+Grotesk:wght@600;700&display=swap">
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:#F7FAF9;color:#172B3A;font:13.5px Inter,system-ui,sans-serif;padding:4px}}
h1{{font:700 20px 'Space Grotesk',system-ui,sans-serif;margin-bottom:10px;color:#142C3E}}
h1 small{{font:12px 'IBM Plex Mono',monospace;color:#64748B;margin-left:10px;font-weight:400}}
.grid{{display:grid;gap:12px;grid-template-columns:1.85fr 1fr 1.15fr;align-items:stretch}}
.col{{display:flex;flex-direction:column;gap:12px;min-width:0}}
.p{{background:#FFFFFF;border:1px solid #E5ECEB;border-radius:10px;padding:16px;box-shadow:0 1px 3px rgba(20,44,62,0.05)}}
h2{{font:600 11px 'IBM Plex Mono',monospace;letter-spacing:.08em;color:{PRIMARY};margin-bottom:10px;text-transform:uppercase}}
.viewer{{flex:1;display:flex;flex-direction:column;gap:8px}}
.toolbar{{display:flex;flex-wrap:wrap;gap:6px;align-items:center;justify-content:space-between}}
.btn-grp{{display:flex;flex-wrap:wrap;gap:6px;align-items:center}}
button{{background:#F1F6F5;color:#172B3A;border:1px solid #CBD8D6;border-radius:6px;
padding:5px 12px;cursor:pointer;font:11.5px 'IBM Plex Mono',monospace}}
button:hover:not(:disabled){{border-color:{PRIMARY};color:{PRIMARY};background:{MINT}}}
button.on{{color:#FFFFFF;border-color:{PRIMARY};background:{PRIMARY}}}
button:disabled{{opacity:.4;cursor:not-allowed}}
.ctrl-row{{display:flex;gap:12px;align-items:center;flex-wrap:wrap;font:11.5px 'IBM Plex Mono',monospace;color:#64748B}}
.ctrl-row input[type=range]{{accent-color:{PRIMARY};width:130px;cursor:pointer}}
.stage{{position:relative;flex:1;display:flex;align-items:center;justify-content:center;
min-height:380px;background:#0F1E2A;border:1px solid #DCE7E5;border-radius:8px;overflow:hidden;cursor:grab}}
.stage.dragging{{cursor:grabbing}}
.layer-wrap{{position:relative;transform-origin:center center;will-change:transform}}
.layer-wrap img{{display:block;max-width:440px;max-height:440px;width:100%;height:auto;
object-fit:contain;user-select:none;-webkit-user-drag:none}}
#ovImg{{position:absolute;top:0;left:0;width:100%;height:100%;pointer-events:none;display:none}}
.hist{{width:100%;height:76px}}
.legend{{font:11px 'IBM Plex Mono',monospace;color:#64748B}}
.bar{{display:grid;grid-template-columns:108px 1fr 48px;gap:8px;align-items:center;margin:9px 0;font:11.5px 'IBM Plex Mono',monospace}}
.bar span{{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#172B3A}}
.track{{height:7px;background:{MINT};border-radius:999px;overflow:hidden}}
.track i{{display:block;height:100%;background:{PRIMARY};border-radius:999px}}
.rings{{display:flex;justify-content:space-around;text-align:center}}
.ring svg{{width:98px}} .ring text{{fill:#142C3E;font:600 20px 'IBM Plex Mono',monospace}}
.ring span{{display:block;font:11px 'IBM Plex Mono',monospace;color:#64748B;text-transform:uppercase;margin-top:2px}}
.radar{{width:100%;max-height:220px}}
.radar .v{{fill:{PRIMARY};font:600 12px 'IBM Plex Mono',monospace}}
.radar .k{{fill:#64748B;font:11px 'IBM Plex Mono',monospace}}
.big{{font:700 17px 'Space Grotesk',sans-serif;color:{state_color};margin-bottom:4px}}
.pred{{font:700 24px 'Space Grotesk',sans-serif;margin:4px 0;color:#142C3E}}
.muted{{color:#64748B;font-size:13px;line-height:1.5}}
ul{{padding-left:18px}}
table{{width:100%;border-collapse:collapse;font:12px 'IBM Plex Mono',monospace}}
td{{padding:6px 4px;border-bottom:1px solid #E5ECEB;color:#334155}} td+td{{text-align:right;color:{PRIMARY};font-weight:600}}
.note{{margin-top:12px;font-size:12px;color:#142C3E;border-left:4px solid {PRIMARY};padding:8px 12px;background:{MINT};border-radius:4px}}
@media(max-width:820px){{.grid{{grid-template-columns:1fr}}}}
</style>

<h1>FULL ANALYSIS <small>{html.escape(filename)}</small></h1>
<div class="grid">
 <div class="col"><div class="p viewer">
  <div class="toolbar">
   <div class="btn-grp">{btn_html}</div>
   <div class="btn-grp">
    <button type="button" id="zOut" title="Zoom out">&minus;</button>
    <span id="zLbl" style="font:11px 'IBM Plex Mono',monospace;color:#64748B;min-width:42px;text-align:center">100%</span>
    <button type="button" id="zIn" title="Zoom in">+</button>
    <button type="button" id="zReset">Reset</button>
   </div>
  </div>
  <div class="ctrl-row">
   <label for="opSlider">Overlay opacity: <strong id="opLbl" style="color:{PRIMARY}">55%</strong></label>
   <input id="opSlider" type="range" min="0" max="100" value="55">
   <span>Scroll to zoom &middot; Drag to pan</span>
  </div>
  <div class="stage" id="stage">
   <div class="layer-wrap" id="wrap">
    <img id="baseImg" src="{base_uri}" alt="MRI scan">
    <img id="ovImg" alt="Overlay">
   </div>
  </div>
  <div class="legend">INTENSITY PROFILE &middot; <span style="color:{PRIMARY}">whole scan</span> &middot; <span style="color:{AMBER}">predicted region</span></div>
  {_histogram(gray, m)}
 </div></div>

 <div class="col">
  <div class="p"><h2>Class probabilities</h2>{probs}</div>
  <div class="p"><h2>Model scores</h2><div class="rings">{_ring(confidence, "Confidence", PRIMARY)}{_ring(1 - entropy, "Sharpness", SUCCESS)}</div></div>
  <div class="p"><h2>Reliability signals</h2>{_radar(axes)}</div>
 </div>

 <div class="col">
  <div class="p"><h2>Prediction</h2>
   <div class="pred">{html.escape(predicted)}</div>
   <div class="big">{html.escape(headline)}</div>
   <div class="muted">{"Calibrated" if calibrated else "Raw softmax, uncalibrated"}</div>
  </div>
  <div class="p"><h2>Segmentation metrics</h2><table>{table}</table></div>
  <div class="p"><h2>Audit reasons</h2><ul class="muted">{why}</ul></div>
  <div class="p"><h2>Input check (experimental)</h2><div class="muted">{flags}</div></div>
 </div>
</div>
<div class="note">Academic research prototype. Not intended for medical diagnosis or clinical decision-making.</div>

<script>
const DATA={{
  base:{repr(base_uri)},
  clahe:{repr(clahe_uri) if clahe_uri else 'null'},
  mask:{repr(mask_uri) if mask_uri else 'null'},
  cam:{repr(cam_uri) if cam_uri else 'null'}
}};
const baseImg=document.getElementById('baseImg'),ovImg=document.getElementById('ovImg');
const opSlider=document.getElementById('opSlider'),opLbl=document.getElementById('opLbl');
const stage=document.getElementById('stage'),wrap=document.getElementById('wrap'),zLbl=document.getElementById('zLbl');
let scale=1,tx=0,ty=0,dragging=false,sx=0,sy=0,mode={repr(default_mode)};

function applyTransform(){{wrap.style.transform=`translate(${{tx}}px,${{ty}}px) scale(${{scale}})`;zLbl.textContent=`${{Math.round(scale*100)}}%`;}}
function setMode(m){{
  mode=m;
  document.querySelectorAll('button[data-mode]').forEach(b=>b.classList.toggle('on',b.dataset.mode===m));
  baseImg.src=(m==='clahe'&&DATA.clahe)?DATA.clahe:DATA.base;
  if(m==='mask'&&DATA.mask){{ovImg.src=DATA.mask;ovImg.style.display='block';ovImg.style.opacity=opSlider.value/100;}}
  else if(m==='cam'&&DATA.cam){{ovImg.src=DATA.cam;ovImg.style.display='block';ovImg.style.opacity=opSlider.value/100;}}
  else{{ovImg.style.display='none';}}
}}
document.querySelectorAll('button[data-mode]').forEach(b=>b.addEventListener('click',()=>setMode(b.dataset.mode)));
opSlider.addEventListener('input',()=>{{opLbl.textContent=opSlider.value+'%';if(mode==='mask'||mode==='cam')ovImg.style.opacity=opSlider.value/100;}});
document.getElementById('zIn').onclick=()=>{{scale=Math.min(4,scale+0.25);applyTransform();}};
document.getElementById('zOut').onclick=()=>{{scale=Math.max(0.5,scale-0.25);applyTransform();}};
document.getElementById('zReset').onclick=()=>{{scale=1;tx=0;ty=0;applyTransform();}};
stage.addEventListener('wheel',e=>{{e.preventDefault();scale=Math.max(0.5,Math.min(4,scale+(e.deltaY<0?0.15:-0.15)));applyTransform();}},{{passive:false}});
stage.addEventListener('pointerdown',e=>{{dragging=true;sx=e.clientX-tx;sy=e.clientY-ty;stage.classList.add('dragging');stage.setPointerCapture(e.pointerId);}});
stage.addEventListener('pointermove',e=>{{if(!dragging)return;tx=e.clientX-sx;ty=e.clientY-sy;applyTransform();}});
stage.addEventListener('pointerup',()=>{{dragging=false;stage.classList.remove('dragging');}});
setMode(mode);applyTransform();
</script>"""
