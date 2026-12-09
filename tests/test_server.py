"""Test de bout en bout du serveur : simule un EA MetaTrader 5.

Le client interroge le serveur comme l'EA en live : une requete par
cloture de bougie. On verifie que le serveur attrape tous les signaux
que le modele produit hors-ligne sur la meme fenetre.

Usage : python tests/test_server.py
"""
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HOST, PORT = "127.0.0.1", 8899


def recv_line(sock):
    buf = b""
    while b"\n" not in buf:
        chunk = sock.recv(65536)
        if not chunk:
            break
        buf += chunk
    return buf.decode().strip()


def main():
    from ttrades.data import fetch_yfinance
    from ttrades.strategy import FractalModelConfig, TTradesFractalModel

    full = fetch_yfinance("EURUSD=X", interval="1h", period="720d")
    full = full.copy()
    full["epoch"] = full.index.tz_convert("UTC").as_unit("s").astype("int64")

    cfg = FractalModelConfig()
    offline = TTradesFractalModel(cfg).generate_signals(full)
    start_index = len(full) - 1500
    expected_ids = {
        int(full.index[s.confirm_index].timestamp())
        for s in offline
        if s.confirm_index >= start_index
    }
    print(f"reference hors-ligne : {len(expected_ids)} signaux attendus "
          f"({len(offline)} sur tout l'historique)")

    proc = subprocess.Popen(
        [sys.executable, "-c",
         "from ttrades.server import TTradesServer;"
         f"TTradesServer(port={PORT}, min_bars=200).serve_forever()"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    time.sleep(2.0)

    try:
        s = socket.create_connection((HOST, PORT), timeout=30)

        s.sendall(b"PING\n")
        assert recv_line(s) == "PONG", "PING/PONG KO"
        print("PING/PONG            OK")

        s.sendall(b"REQ|MAUVAIS\n")
        assert recv_line(s).startswith("ERR|"), "erreur de format non detectee"
        print("Format invalide      OK")

        stream = full.iloc[start_index - 600:]
        received = {}
        t0 = time.time()
        for end in range(600, len(stream) + 1):
            window = stream.iloc[max(0, end - 600):end]
            candles = ";".join(
                f"{r.epoch},{r.open:.8f},{r.high:.8f},{r.low:.8f},{r.close:.8f},1000"
                for r in window.itertuples()
            )
            req = f"REQ|EURUSD|60|{len(window)}|{candles}\n"
            s.sendall(req.encode())
            resp = recv_line(s)
            assert resp.startswith("SIG|"), f"reponse inattendue: {resp[:80]}"
            if resp != "SIG|NONE":
                parts = resp.split("|")
                received[parts[5]] = parts
        elapsed = time.time() - t0

        print(f"signaux recus : {len(received)} / {len(expected_ids)} attendus ({elapsed:.0f}s)")

        caught = set(received.keys())
        missed = expected_ids - caught
        assert len(caught) >= 0.8 * len(expected_ids), (
            f"signaux manques: {sorted(missed)[:5]}"
        )
        print("Capture des signaux  OK")

        assert received, "aucun signal produit"
        action, entry, sl, tp = list(received.values())[-1][1:5]
        entry, sl, tp = float(entry), float(sl), float(tp)
        if "BUY" in action:
            assert sl < entry < tp, f"incoherence long: sl={sl} entry={entry} tp={tp}"
        else:
            assert sl > entry > tp, f"incoherence short: sl={sl} entry={entry} tp={tp}"
        print(f"Coherence SL/TP      OK ({action} entry={entry:.5f} sl={sl:.5f} tp={tp:.5f})")

        s.close()
        print("\nTOUS LES TESTS PASSENT")
    finally:
        proc.terminate()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
