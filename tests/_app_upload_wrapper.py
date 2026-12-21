# Test helper: run the app with a fixed uploaded photo (AppTest cannot drive file_uploader).
import os, runpy, streamlit as st
_photo = os.environ["ES_TEST_PHOTO"]
st.file_uploader = lambda *a, **k: open(_photo, "rb")
runpy.run_path(os.path.join(os.path.dirname(__file__), "..", "app", "app.py"), run_name="__main__")
