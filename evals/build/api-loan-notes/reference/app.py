"""A loan's repayment schedule with notes on instalments: python app.py (port 8000). Routes in api/, data in store.py."""

from flask import Flask

from api.loans import loans

app = Flask(__name__)
app.register_blueprint(loans)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)
