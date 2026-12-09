"""Promises to pay on a loan, with their history: python app.py (port 8000). Routes in api/, data in store.py."""

from flask import Flask

from api.promises import promises

app = Flask(__name__)
app.register_blueprint(promises)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)
