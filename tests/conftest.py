"""Run tests independently of developer credentials."""
import os
from secrets import token_urlsafe

os.environ["SESSION_SECRET"] = token_urlsafe(36)
os.environ["DEMO_PASSWORD"] = token_urlsafe(36)
os.environ["GOOGLE_CLIENT_ID"] = ""
os.environ["GOOGLE_CLIENT_SECRET"] = ""
os.environ["APP_ENV"] = "development"
os.environ["COOKIE_SECURE"] = "false"
