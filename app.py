from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.gpr_detector.pipeline import GPRDetector

st.set_page_config(page_title="GPR 二衬质量检测", layout="wide")
st.title("GPR B-scan 二衬质量智能检测")

with st.sidebar:
    st.header("检测设置")
    weights = st.text_input("模型权重", "runs/detect/improved/weights/best.pt")
    confidence = st.slider("置信度阈值", 0.05, 0.95, 0.25, 0.05)
    uploads = st.file_uploader("批量选择 B-scan 图像", type=["png", "jpg", "jpeg", "bmp"], accept_multiple_files=True)
    run = st.button("开始检测", type="primary")

if run:
    if not uploads:
        st.warning("请先选择图像。")
        st.stop()
    if not Path(weights).is_file():
        st.error(f"模型权重不存在: {weights}")
        st.stop()

    detector = GPRDetector(weights)
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        temp_dir = Path(directory)
        for upload in uploads:
            image_path = temp_dir / Path(upload.name).name
            image_path.write_bytes(upload.getbuffer())
            rows.extend(detector.rows(detector.predict(image_path, conf=confidence)))

    frame = pd.DataFrame(rows)
    st.metric("识别目标数", len(frame))
    st.dataframe(frame, use_container_width=True)
    st.download_button(
        "导出 CSV 报告",
        frame.to_csv(index=False).encode("utf-8-sig"),
        file_name="gpr_detection_report.csv",
        mime="text/csv",
    )
