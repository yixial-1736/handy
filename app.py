"""Handy: Mac app entry point (native window via pywebview; falls back to the default browser)."""
import logging, sys, threading, webbrowser

import hk_server


def main():
    browser = "--browser" in sys.argv
    srv, port = hk_server.start(0, app_mode=not browser)
    for arg in sys.argv[1:]:                      # open -a Handy --args <subject or SUBJECTS_DIR> ...
        if not arg.startswith("-"):
            try:
                names = hk_server.ST.open(arg); hk_server.ST.last = names[0]; hk_server.ST._persist()
            except Exception:
                logging.getLogger("hk").exception("could not open %s", arg)
    url = f"http://127.0.0.1:{port}/"
    log = logging.getLogger("hk")
    if not browser:
        try:
            import webview
            win = webview.create_window(hk_server.APP_NAME, url, width=1480, height=940, min_size=(1000, 650))

            def pick():
                r = win.create_file_dialog(webview.FileDialog.FOLDER)
                return r[0] if r else None
            hk_server._PICKER = pick
            webview.start()
            return
        except Exception:
            log.exception("native window failed; using the browser")
    webbrowser.open(url)
    print(f"{hk_server.APP_NAME}: {url}  (Ctrl-C to quit)", flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    main()
