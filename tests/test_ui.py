"""Run browser journeys against a disposable app and SQLite database."""
import os
import socket
import threading
import time

from uuid import uuid4

import pytest

@pytest.fixture
def web_url(tmp_path):
    if os.getenv("WEB_TEST_URL"):
        yield os.environ["WEB_TEST_URL"]
        return

    import uvicorn
    from app.database import Base, connect
    from app.main import create_app
    from app.settings import Settings

    url = f"sqlite:///{(tmp_path / 'ui.db').as_posix()}"
    engine = connect(url)
    Base.metadata.create_all(engine)
    engine.dispose()
    app = create_app(Settings(_env_file=None, database_url=url, demo_enabled=True,
                              prediction_log_dir=tmp_path, prediction_output_dir=tmp_path))
    server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="warning"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 120
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    pytest.fail("Disposable UI server failed to start")
                time.sleep(0.1)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=15)


def test_browser_journeys(web_url):
    from playwright.sync_api import sync_playwright
    errors = []
    with sync_playwright() as driver:
        browser = driver.chromium.launch(channel=os.getenv("WEB_BROWSER") or None)
        page = browser.new_page()
        page.set_default_timeout(15000)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(web_url)
        for width in (375,1440):
            page.set_viewport_size({"width":width,"height":900})
            assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
            page.wait_for_function("document.fonts.status === 'loaded'")
            page.screenshot(path=f"logs/landing-{width}.png",full_page=True)
        page.get_by_text("Try the demo").click()
        page.wait_for_url("**/dashboard")
        page.goto(web_url+"/predict-page")
        page.locator("#example").click()
        page.get_by_text("Predict status", exact=True).click()
        page.wait_for_url("**/predictions/*")
        page.locator(".explain").click()
        page.locator(".explain + div .legend").first.wait_for()
        page.goto(web_url+"/batch")
        page.set_input_files("input[type=file]", {"name":"pump.csv","mimeType":"text/csv",
                                                  "buffer":b"id,region\n44,Iringa\n45,Manyara"})
        page.get_by_text("Run predictions").click()
        page.wait_for_url("**/batch/*")
        with page.expect_download() as event:
            page.get_by_text("Download results").click()
        assert "predicted" in event.value.path().read_text()
        page.goto(web_url+"/history")
        page.locator("a.details").first.click()
        page.locator("dialog #result").wait_for()
        page.keyboard.press("Escape")
        for width, height in [(375,812),(390,844),(768,1024),(1024,768),(1366,768),(1440,900),(1920,1080)]:
            page.set_viewport_size({"width":width,"height":height})
            for path in ["/dashboard","/predict-page","/batch","/history","/model","/profile"]:
                assert page.goto(web_url+path).ok
                for _ in range(2):
                    assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth"), (path,width)
                    page.locator(".theme").click()
                if width in (375,1440) and path == "/dashboard":
                    page.screenshot(path=f"logs/ui-{width}.png", full_page=True)
                    page.locator(".theme").click()
                    page.wait_for_timeout(250)
                    page.screenshot(path=f"logs/dark-{width}.png",full_page=True)
                    page.locator(".theme").click()
                if width == 375 and path == "/profile":
                    page.locator(".menu").click()
                    assert page.locator("aside").is_visible()
                    page.keyboard.press("Escape")
        page.get_by_text("Sign out", exact=True).click()
        page.wait_for_url(web_url+"/")
        page.goto(web_url+"/signup")
        name = "user"+uuid4().hex[:10]+"@example.org"
        secret = uuid4().hex
        page.fill("[name=full_name]", "Jamie Test")
        page.fill("[name=email]",name)
        page.fill("[name=password]",secret)
        page.fill("[name=confirm_password]",secret)
        page.locator('form[action="/signup"] button:not([type=button])').click()
        page.wait_for_url("**/dashboard")
        page.get_by_text("Sign out", exact=True).click()
        page.wait_for_url(web_url+"/")
        page.goto(web_url+"/login")
        page.fill("[name=email]",name)
        page.fill("[name=password]",secret)
        page.locator('form[action="/login"] button:not([type=button])').click()
        page.wait_for_url("**/dashboard")
        browser.close()
    assert not errors
