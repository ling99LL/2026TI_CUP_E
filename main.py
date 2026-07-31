#!/usr/bin/env python3
"""Jetson Nano puzzle system entry point."""

from puzzle import create_application


def main():
    application, controller, config = create_application()
    controller.start()
    try:
        application.run(
            host=config["system"]["host"],
            port=int(config["system"]["port"]),
            threaded=True,
            debug=False,
            use_reloader=False,
        )
    finally:
        controller.close()


if __name__ == "__main__":
    main()

