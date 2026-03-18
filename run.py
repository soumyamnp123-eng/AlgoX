import os
import platform
import sys
import streamlit.web.cli as stcli

# Monkeypatch the broken WMI subsystem call that hangs Python on Windows
platform.system = lambda: "Windows"
platform.release = lambda: "10"
platform.version = lambda: "10.0.19041"

# Skip Streamlit email prompts to prevent hanging in headless mode
os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
os.environ["STREAMLIT_SERVER_HEADLESS"] = "true"

if __name__ == "__main__":
    sys.argv = ["streamlit", "run", "app.py", "--server.port", "8525"]
    stcli.main()
