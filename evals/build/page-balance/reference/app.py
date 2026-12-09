"""A page that shows an account's available balance: python app.py (port 5000). The page is in static/, routes in api/."""

from flask import Flask

from api.accounts import accounts

app = Flask(__name__)
app.register_blueprint(accounts)


@app.get("/")
def page():
    return app.send_static_file("index.html")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
