"""A JSON API over the bank for a customer's accounts: python app.py (port 8000). Routes in api/."""

from flask import Flask

from api.accounts import accounts

app = Flask(__name__)
app.register_blueprint(accounts)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)
