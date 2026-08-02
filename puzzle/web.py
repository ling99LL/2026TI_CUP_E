"""Flask API and offline static user interface."""

import os
import time

from flask import Flask, Response, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from .controller import MODE_METADATA


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_ROOT = os.path.join(PROJECT_ROOT, "web")


def _json_payload():
    return request.get_json(silent=True) or {}


def create_web_app(controller, config):
    application = Flask(
        __name__,
        static_folder=None,
    )
    application.config["JSON_AS_ASCII"] = False
    application.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
    application.config["MAX_CONTENT_LENGTH"] = 16 * 1024

    @application.before_request
    def protect_mutating_api():
        if request.method != "POST" or not request.path.startswith("/api/"):
            return None
        if not request.is_json:
            return jsonify(
                {"ok": False, "message": "请求必须使用 application/json"}
            ), 415
        origin = request.headers.get("Origin")
        expected_origin = request.host_url.rstrip("/")
        if origin and origin.rstrip("/") != expected_origin:
            return jsonify(
                {"ok": False, "message": "请求来源不受信任"}
            ), 403
        return None

    @application.after_request
    def add_headers(response):
        if request.path.startswith("/api/") or request.path == "/":
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
        return response

    @application.route("/")
    def index():
        return send_from_directory(WEB_ROOT, "index.html")

    @application.route("/assets/<path:filename>")
    def assets(filename):
        return send_from_directory(WEB_ROOT, filename)

    @application.route("/api/v1/health")
    def health():
        status = controller.status()
        code = 200 if status["camera"]["connected"] else 503
        return (
            jsonify(
                {
                    "ok": code == 200,
                    "state": status["state"],
                    "camera": status["camera"],
                    "motion": status["motion"],
                }
            ),
            code,
        )

    @application.route("/api/v1/status")
    def status():
        return jsonify(controller.status())

    @application.route("/api/v1/capabilities")
    def capabilities():
        return jsonify(controller.capabilities())

    @application.route("/api/v1/modes")
    def modes():
        return jsonify({"modes": list(MODE_METADATA.values())})

    @application.route("/api/v1/mode", methods=["POST"])
    def set_mode():
        payload = _json_payload()
        ok, message = controller.set_mode(payload.get("mode"))
        return jsonify({"ok": ok, "message": message}), (200 if ok else 409)

    @application.route("/api/v1/runs", methods=["POST"])
    def start_run():
        payload = _json_payload()
        idempotency_key = (
            request.headers.get("Idempotency-Key")
            or payload.get("idempotency_key")
        )
        ok, message, run_id = controller.start_run(
            payload.get("mode"),
            idempotency_key,
        )
        return (
            jsonify(
                {
                    "ok": ok,
                    "message": message,
                    "run_id": run_id,
                }
            ),
            202 if ok else 409,
        )

    @application.route("/api/v1/runs/abort", methods=["POST"])
    def abort_run():
        payload = _json_payload()
        ok, message = controller.abort_run(
            payload.get("reason", "网页安全停止")
        )
        return jsonify({"ok": ok, "message": message}), (200 if ok else 409)

    @application.route("/api/v1/plans/preview", methods=["POST"])
    def request_plan_preview():
        payload = _json_payload()
        ok, message, preview_id = controller.request_plan_preview(
            payload.get("mode")
        )
        return (
            jsonify(
                {
                    "ok": ok,
                    "message": message,
                    "preview_id": preview_id,
                    "no_serial_tx": True,
                }
            ),
            202 if ok else 409,
        )

    @application.route("/api/v1/plans/preview/clear", methods=["POST"])
    def clear_plan_preview():
        ok, message = controller.clear_plan_preview()
        return (
            jsonify(
                {
                    "ok": ok,
                    "message": message,
                    "no_serial_tx": True,
                }
            ),
            200 if ok else 409,
        )

    @application.route("/api/v1/reset", methods=["POST"])
    def reset():
        ok, message = controller.reset()
        return jsonify({"ok": ok, "message": message}), (200 if ok else 409)

    @application.route("/api/v1/calibration/background", methods=["POST"])
    def capture_background():
        ok, message = controller.capture_background()
        return jsonify({"ok": ok, "message": message}), (200 if ok else 409)

    @application.route("/api/v1/calibration/snapshot")
    def calibration_snapshot():
        image = controller.calibration_snapshot()
        if image is None:
            return jsonify({"ok": False, "message": "摄像头未就绪"}), 503
        return Response(image, mimetype="image/jpeg")

    @application.route("/api/v1/calibration/paper", methods=["POST"])
    def set_paper_corners():
        payload = _json_payload()
        corners = payload.get("corners") or payload.get("corners_px")
        if not corners or len(corners) != 4:
            return jsonify({"ok": False, "message": "需要 4 个角点"}), 400
        ok, message = controller.set_paper_corners(corners)
        return jsonify({"ok": ok, "message": message}), (200 if ok else 409)

    @application.route("/api/v1/calibration/paper/clear", methods=["POST"])
    def clear_paper_corners():
        ok, message = controller.clear_paper_corners()
        return jsonify({"ok": ok, "message": message}), (200 if ok else 409)

    @application.route("/api/v1/events")
    def events():
        after = request.args.get("after", default=0, type=int)
        status_payload = controller.status()
        filtered = [
            event
            for event in status_payload["events"]
            if int(event["id"]) > after
        ]
        return jsonify(
            {
                "events": filtered,
                "last_id": status_payload["event_id"],
            }
        )

    @application.route("/api/v1/snapshot.jpg")
    def snapshot():
        image = controller.snapshot()
        if image is None:
            return Response(status=503)
        return Response(image, mimetype="image/jpeg")

    @application.route("/api/v1/debug/<kind>.jpg")
    def diagnostic_snapshot(kind):
        if kind not in ("raw", "mask"):
            return Response(status=404)
        image = controller.diagnostic_snapshot(kind)
        if image is None:
            return Response(status=503)
        return Response(image, mimetype="image/jpeg")

    @application.route("/api/v1/preview.mjpg")
    def preview():
        def generate():
            version = 0
            while True:
                image, next_version = controller.wait_for_jpeg(
                    after_version=version,
                    timeout=2.0,
                )
                if image is None:
                    time.sleep(0.08)
                    continue
                version = next_version
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: "
                    + str(len(image)).encode("ascii")
                    + b"\r\n\r\n"
                    + image
                    + b"\r\n"
                )

        response = Response(
            generate(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        response.headers["Pragma"] = "no-cache"
        response.headers["X-Accel-Buffering"] = "no"
        return response

    @application.errorhandler(404)
    def not_found(_error):
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "message": "接口不存在"}), 404
        return send_from_directory(WEB_ROOT, "index.html")

    @application.errorhandler(Exception)
    def internal_error(error):
        if isinstance(error, HTTPException):
            return jsonify(
                {
                    "ok": False,
                    "message": error.description,
                }
            ), error.code
        application.logger.exception("request failed")
        return jsonify({"ok": False, "message": "服务器内部错误"}), 500

    return application
