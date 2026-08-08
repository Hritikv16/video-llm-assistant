import streamlit as st
import requests
import time

API_BASE = "http://127.0.0.1:8000"

st.set_page_config(page_title="Video LLM Assistant", layout="wide")
st.title("Video LLM Assistant")

st.markdown("Upload a video to get a chapter-wise summary and ask questions about it.")

# Session state for video_id
if "video_id" not in st.session_state:
    st.session_state.video_id = None

# Sidebar: upload video
with st.sidebar:
    st.header("1. Upload Video")
    uploaded_file = st.file_uploader("Choose a video file", type=["mp4", "mov", "avi"])

    if uploaded_file is not None:
        if st.button("Process Video"):
            with st.spinner("Processing video (this may take a few minutes)..."):
                files = {"file": uploaded_file.getvalue()}
                try:
                    resp = requests.post(f"{API_BASE}/process", files=files, timeout=600)
                    resp.raise_for_status()
                    data = resp.json()
                    st.session_state.video_id = data["video_id"]
                    st.success(f"Processed! Video ID: {data['video_id']}")
                except Exception as e:
                    st.error(f"Error processing video: {e}")

# Main area: summary + Q&A
if st.session_state.video_id:
    st.header("2. Summary & Q&A")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Summary")
        if st.button("Fetch Summary"):
            try:
                resp = requests.get(f"{API_BASE}/summary/{st.session_state.video_id}")
                resp.raise_for_status()
                summary_data = resp.json()
                st.json(summary_data)
                st.info("Summary file path is shown above. In a fuller version, the full text summary will be displayed here.")
            except Exception as e:
                st.error(f"Error fetching summary: {e}")

    with col2:
        st.subheader("Ask a Question")
        question = st.text_input("Your question")
        if st.button("Ask"):
            if not question:
                st.warning("Please enter a question.")
            else:
                payload = {
                    "video_id": st.session_state.video_id,
                    "question": question
                }
                with st.spinner("Thinking..."):
                    try:
                        resp = requests.post(f"{API_BASE}/ask", json=payload, timeout=120)
                        resp.raise_for_status()
                        data = resp.json()
                        st.write("Answer:", data["answer"])
                    except Exception as e:
                        st.error(f"Error asking question: {e}")

    st.markdown("---")
    st.caption(f"Current video_id: `{st.session_state.video_id}`")
else:
    st.info("No video processed yet. Upload a video from the sidebar to begin.")
