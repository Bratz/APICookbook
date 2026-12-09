"""A JSON API for the blocks on an account: python app.py (port 8000). Routes in api/."""

from flask import Flask

from api.blocks import blocks

app = Flask(__name__)
app.register_blueprint(blocks)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)
