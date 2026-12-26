import json, os, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication, QMessageBox
from kinelens import editor, fitting, studio, assistant
from kinelens.gui import Window

app = QApplication.instance() or QApplication([])


class Tables(unittest.TestCase):
    def test_every_template_simulates_and_round_trips(self):
        for name, (kind, a, b, extra) in editor.TEMPLATES.items():
            table = editor.Reactions()
            table.add(kind, a, b, extra)
            rx = table.toPlainText()
            edges = fitting.reactions(rx)
            start = {n: 1 for n in edges[0][0]}
            fitting.simulate(rx, [0.3] * len(edges), [0.5], start, 2)
            table.setPlainText(rx)
            self.assertEqual(table.toPlainText(), rx, name)

    def test_experiment_table_blanks(self):
        e = editor.Experiments()
        e.sync(["A", "B"])
        e.setPlainText("A=1\nt A B\n0 1 0\n1 0.7408 0.2592\n2 0.5488 0.4512")
        e.tabs.widget(0).data.item(1, 2).setText("")
        self.assertAlmostEqual(fitting.fit("A -> B", e.toPlainText())["k"][0], 0.3, places=3)

    def test_custom_reaction_orders(self):
        _, y, _ = studio.mass("A -> B ; 0.1 ; order A=0", {"A": 1}, 5)
        self.assertAlmostEqual(y["A"][-1], 0.5, places=4)

    def test_chat_runs_fit(self):
        reply = 'ok\n```action\n{"reactions": "A <-> B", "run": "fit"}\n```'

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"choices": [{"message": {"content": reply}}]}).encode())

            def log_message(self, *a):
                pass

        server = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        os.environ.update(KINELENS_URL=f"http://127.0.0.1:{server.server_port}/v1", KINELENS_MODEL="mock")
        errors = []
        QMessageBox.warning = lambda *a: errors.append(a[-1])
        w = Window()

        def wait():
            for _ in range(600):
                app.processEvents()
                if w.worker and w.worker.isRunning():
                    w.worker.wait(50)

        wait()
        w.prompt.setText("fit")
        w.send_chat()
        wait()
        w.srun()
        server.shutdown()
        self.assertEqual(errors, [])
        self.assertIn("k =", w.fout.toPlainText())
