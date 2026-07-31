"""Jetson puzzle package."""

__version__ = "1.0.0"


def create_application(config_path=None):
    # Keep hardware and OpenCV imports lazy so protocol/config tooling can run
    # on a development PC without a Jetson vision stack.
    from .config import load_config
    from .controller import PuzzleController
    from .web import create_web_app

    config = load_config(config_path)
    controller = PuzzleController(config)
    application = create_web_app(controller, config)
    return application, controller, config
