"""Giao dien demo hieu dinh cau tieng Viet va tieng Anh bang Streamlit."""

from pathlib import Path

import streamlit as st

from diff_view import UNCHANGED_MESSAGE, build_diff
from predict import Proofreader

SAMPLE_CASES = {
    "vi": [
        ("Chính tả", "Trang sẻ ở lại đến trưa."),
        ("Ngữ pháp", "Tôi đã đọc ba cuốn những sách này."),
        ("Cấu trúc", "Qua khảo sát này cho thấy nhu cầu tăng."),
        ("Câu đúng", "Hà đã gửi lại bản báo cáo."),
    ],
    "en": [
        ("Spelling", "Could you chek my notes?"),
        ("Grammar", "She go to class every day."),
        ("Structure", "I wonder where is the library."),
        ("Clean", "The news is good."),
    ],
}


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def load_proofreader(checkpoint_dir: str) -> Proofreader:
    return Proofreader(checkpoint_dir)


st.set_page_config(page_title="ViEn Transformer Proofreading", page_icon="✍️", layout="centered")
st.title("✍️ Hiệu đính câu Việt – Anh (mT5-small)")
st.caption("Nhập một câu tiếng Việt hoặc tiếng Anh để rà soát chính tả, ngữ pháp và cấu trúc câu.")

with st.sidebar:
    st.header("Cấu hình")
    checkpoint_dir = st.text_input("Thư mục checkpoint", value="artifacts/constrained-varied")
    ckpt_exists = Path(checkpoint_dir).is_dir()
    if ckpt_exists:
        st.success("Đã tìm thấy thư mục checkpoint.")
    else:
        st.warning("Chưa thấy thư mục checkpoint. Hãy sao chép checkpoint vào đường dẫn trên trước khi chạy.")

lang = st.radio(
    "Chọn ngôn ngữ",
    options=["vi", "en"],
    format_func=lambda x: "Tiếng Việt (vi)" if x == "vi" else "Tiếng Anh (en)",
    horizontal=True,
)

if "input_text" not in st.session_state:
    st.session_state.input_text = SAMPLE_CASES["vi"][0][1]

st.markdown("**Ví dụ mẫu (bấm để điền nhanh):**")
cols = st.columns(len(SAMPLE_CASES[lang]))
for col, (label, sample_sentence) in zip(cols, SAMPLE_CASES[lang]):
    if col.button(label, use_container_width=True):
        st.session_state.input_text = sample_sentence

text = st.text_area("Câu cần hiệu đính", key="input_text", height=110, placeholder="Nhập câu tại đây...")

st.markdown(
    """
    <style>
    .diff-box {
        padding: 14px 16px;
        border-radius: 8px;
        background-color: #f8f9fb;
        border: 1px solid #e1e4e8;
        font-size: 1.08rem;
        line-height: 1.7;
    }
    del.err-del {
        background-color: #ffdce0;
        color: #b31d28;
        padding: 2px 5px;
        border-radius: 4px;
        text-decoration: line-through;
    }
    ins.fix-ins {
        background-color: #dcffe4;
        color: #176f2c;
        padding: 2px 5px;
        border-radius: 4px;
        text-decoration: none;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if st.button("Hiệu đính câu", type="primary", use_container_width=True):
    if not text.strip():
        st.error("Vui lòng nhập nội dung câu trước khi hiệu đính.")
    elif not ckpt_exists:
        st.error(f"Không tìm thấy checkpoint tại `{checkpoint_dir}`.")
    else:
        reader = load_proofreader(checkpoint_dir)
        corrected = reader.correct(text, lang)
        diff_info = build_diff(text, corrected)

        st.subheader("Kết quả")
        if not diff_info["changed"]:
            st.info(UNCHANGED_MESSAGE)
        else:
            st.markdown(f'<div class="diff-box">{diff_info["html"]}</div>', unsafe_allow_html=True)
            st.text_input("Câu sau hiệu đính", value=corrected)

            edits = [op for op in diff_info["ops"] if op["tag"] != "equal"]
            if edits:
                st.markdown("**Chi tiết thay đổi:**")
                for op in edits:
                    st.write(f"- `{op['source_text'] or '∅'}` → `{op['target_text'] or '∅'}` ({op['hint']})")