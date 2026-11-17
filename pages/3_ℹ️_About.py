"""
pages/3_ℹ️_About.py
Project Details, Velalar College of Engineering and Technology, Team, Methodology & Disclaimers.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.ui_components import (
    init_page,
    render_page_header,
    render_medical_disclaimer,
)

init_page("About — NeuroVision AI", "", "About")

render_page_header(
    "About NeuroVision AI",
    "Academic research prototype for AI-assisted brain tumor detection, 2D segmentation & explainability",
    "B.E. Mini-Project 2024–25",
)

# ── Academic Affiliation ──────────────────────────────────────
st.markdown("""
<div class="nv-card">
    <div class="nv-card-header">Academic Context &amp; Affiliation</div>
    <table style="width:100%; border-collapse:collapse; font-size:0.92rem;">
        <tr>
            <td style="padding:0.55rem 0; color:var(--text-muted); width:35%;">Institution</td>
            <td style="padding:0.55rem 0; color:var(--text-primary); font-weight:600;">
                Velalar College of Engineering and Technology (Autonomous), Erode, Tamil Nadu
            </td>
        </tr>
        <tr style="border-top:1px solid var(--border);">
            <td style="padding:0.55rem 0; color:var(--text-muted);">Department</td>
            <td style="padding:0.55rem 0; color:var(--text-primary); font-weight:500;">
                Department of Computer Science &amp; Engineering
            </td>
        </tr>
        <tr style="border-top:1px solid var(--border);">
            <td style="padding:0.55rem 0; color:var(--text-muted);">Programme / Year</td>
            <td style="padding:0.55rem 0; color:var(--text-primary); font-weight:500;">
                B.E. Computer Science &amp; Engineering · Academic Year 2024–25
            </td>
        </tr>
        <tr style="border-top:1px solid var(--border);">
            <td style="padding:0.55rem 0; color:var(--text-muted);">Domain</td>
            <td style="padding:0.55rem 0; color:var(--text-primary); font-weight:500;">
                Medical Imaging Informatics &amp; Explainable Artificial Intelligence (XAI)
            </td>
        </tr>
    </table>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Project Team ──────────────────────────────────────────────
st.markdown('<div class="nv-card-header">Project Engineering Team</div>', unsafe_allow_html=True)

team_members = [
    {"name": "Santhosh S",    "role": "Lead Architect & Model Integration"},
    {"name": "Sujith M",      "role": "Deep Learning & Model Training"},
    {"name": "Thilak VR",     "role": "Data Engineering & Preprocessing"},
    {"name": "Meiyarasan S",  "role": "Frontend UX & Validation Engineering"},
]

cols = st.columns(4)
for col, member in zip(cols, team_members):
    with col:
        st.markdown(f"""
        <div class="nv-team-card">
            <div style="font-size:2rem; margin-bottom:0.5rem; filter:drop-shadow(0 4px 10px rgba(10,132,255,0.25));">👨‍💻</div>
            <div class="nv-team-name">{member["name"]}</div>
            <div class="nv-team-role">{member["role"]}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Core Objectives ───────────────────────────────────────────
st.markdown("""
<div class="nv-card">
    <div class="nv-card-header">Research Objectives &amp; Scope</div>
    <ul style="color:var(--text-secondary); font-size:0.92rem; line-height:1.8; margin:0; padding-left:1.25rem;">
        <li><b>Four-Class Pathology Classification:</b> Apply transfer learning with EfficientNet-B0 to differentiate Glioma, Meningioma, Pituitary Tumor, and Healthy Brain on 2D axial MRI scans.</li>
        <li><b>Pixel-Level Tumor Delineation:</b> Develop a 2D U-Net encoder-decoder architecture with skip connections for precise spatial localization on the BRISC benchmark dataset.</li>
        <li><b>Interpretable Visual Explanations:</b> Utilize Grad-CAM (Gradient-weighted Class Activation Mapping) targeting the final MBConv convolutional layer to produce intuitive attention heatmaps.</li>
        <li><b>Transparent Scientific Evaluation:</b> Eliminate synthetic or simulated results; explicitly indicate when models require training and enforce strict train/test data separation.</li>
        <li><b>Interactive Medical Dashboard:</b> Provide an accessible, responsive, dark-mode radiological research environment built on Streamlit and PyTorch.</li>
    </ul>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── References ────────────────────────────────────────────────
with st.expander("📚 Scientific Literature & Citations"):
    st.markdown("""
    1. **Brain Tumor MRI Dataset** — Cheng, J. (2017). *Brain tumor dataset*. Figshare.
       [doi:10.6084/m9.figshare.1512427](https://doi.org/10.6084/m9.figshare.1512427)

    2. **U-Net: Convolutional Networks for Biomedical Image Segmentation** — Ronneberger, O., Fischer, P., & Brox, T. (2015).
       *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, LNCS 9351, pp. 234–241.

    3. **EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks** — Tan, M., & Le, Q. V. (2019).
       *International Conference on Machine Learning (ICML)*, PMLR 97:6105–6114.

    4. **Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization** — Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017).
       *IEEE International Conference on Computer Vision (ICCV)*, pp. 618–626.

    5. **Contrast Limited Adaptive Histogram Equalization (CLAHE)** — Zuiderveld, K. (1994).
       *Graphics Gems IV*, Academic Press Professional, pp. 474–485.
    """)

st.divider()

# ── Full Medical & Ethical Disclaimer ─────────────────────────
st.markdown("""
<div class="nv-disclaimer">
    <b>Regulatory, Ethical &amp; Clinical Use Notice:</b><br>
    NeuroVision AI is strictly an <b>academic computer science research prototype</b> developed by undergraduate engineering students at <b>Velalar College of Engineering and Technology (Autonomous), Erode</b>. It has <b>not received clearance from regulatory bodies (such as CDSCO, FDA, or CE)</b> for clinical diagnostic use, therapeutic decision-making, surgical planning, or direct patient triage. All outputs, probabilities, segmentations, and heatmaps are experimental and intended exclusively for research education and methodology benchmarking. Always consult licensed medical specialists and certified radiologists for clinical interpretations.
</div>
""", unsafe_allow_html=True)
