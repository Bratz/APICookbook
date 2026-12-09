"""A watchlist of bank accounts, kept in SQLite: python app.py (port 8000). Routes in api/, data in store.py."""

from flask import Flask

from api.watchlist import watchlist

app = Flask(__name__)
app.register_blueprint(watchlist)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)
