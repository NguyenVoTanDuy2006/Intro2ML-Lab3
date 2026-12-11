def main() -> None:
    from uvicorn import run

    run("lab3.app:app", host="127.0.0.1", port=8000)
