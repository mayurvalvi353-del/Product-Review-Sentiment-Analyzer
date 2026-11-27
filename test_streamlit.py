
import streamlit as st
import requests

st.set_page_config(page_title="Dashboard Test")

st.title("Product Review Analyzer")
st.success("Streamlit is working!")

try:
    response = requests.get(
        "http://127.0.0.1:5000/health",
        timeout=5
    )
    st.write("API status:", response.status_code)
    st.json(response.json())
except requests.RequestException as error:
    st.error(f"API connection failed: {error}")