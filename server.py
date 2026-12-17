"""Starts the website for hosting. It sends the page files compressed, so they stay small.

On your own computer, use:  streamlit run app.py
"""
from starlette.middleware import Middleware
from starlette.middleware.gzip import GZipMiddleware
from streamlit.starlette import App

app = App("app.py", middleware=[Middleware(GZipMiddleware, minimum_size=1000)])
