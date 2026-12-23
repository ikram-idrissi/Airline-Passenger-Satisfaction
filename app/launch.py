"""Start the application: python app/launch.py [streamlit options]."""

from pathlib import Path
import sys

from streamlit.web.cli import main

if __name__ == "__main__":
    app = Path(__file__).resolve().with_name("streamlit_app.py")
    sys.argv = ["streamlit", "run", str(app), *sys.argv[1:]]
    main()
