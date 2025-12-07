import unittest
import logging
from io import StringIO

from src.utils.logger import get_logger


class LoggerTests(unittest.TestCase):
    def setUp(self):
        # Ensure isolation by clearing handlers for both the default and a custom logger name
        self.default_name = "trading_app"
        self.custom_name = "test_logger_component"
        for name in {self.default_name, self.custom_name}:
            logger = logging.getLogger(name)
            logger.handlers = []
            logger.setLevel(logging.NOTSET)

    def tearDown(self):
        # Clean up any handlers to avoid leaking state across tests
        for name in {self.default_name, self.custom_name}:
            logger = logging.getLogger(name)
            for h in list(logger.handlers):
                try:
                    h.close()
                except Exception:
                    pass
            logger.handlers = []
            logger.setLevel(logging.NOTSET)

    def _get_stream_handler(self, logger: logging.Logger):
        handlers = [h for h in logger.handlers if isinstance(h, logging.StreamHandler)]
        self.assertTrue(handlers, "Expected at least one StreamHandler on the logger")
        return handlers[0]

    def test_returns_default_named_logger(self):
        # Should return a logger with the default name when none is provided
        logger = get_logger()
        self.assertEqual(logger.name, self.default_name)

    def test_sets_logger_level_info(self):
        # Should set logger level to INFO
        logger = get_logger(self.custom_name)
        self.assertEqual(logger.level, logging.INFO)

    def test_adds_single_stream_handler_only_once(self):
        # Should add only one StreamHandler and not duplicate on subsequent calls
        logger1 = get_logger(self.custom_name)
        handler_count_first = len(logger1.handlers)
        logger2 = get_logger(self.custom_name)
        handler_count_second = len(logger2.handlers)

        self.assertIs(logger1, logger2, "get_logger should return the same logger instance for the same name")
        self.assertEqual(handler_count_first, 1, "Expected exactly one handler after first call")
        self.assertEqual(handler_count_second, 1, "Expected no additional handlers after second call")

    def test_stream_handler_level_and_formatter(self):
        # Should configure StreamHandler with level INFO and the expected formatter
        logger = get_logger(self.custom_name)
        h = self._get_stream_handler(logger)

        self.assertEqual(h.level, logging.INFO)
        fmt = getattr(h.formatter, "_fmt", None)
        self.assertEqual(
            fmt,
            "%(asctime)s - %(levelname)s - %(message)s",
            "Unexpected formatter format string",
        )

    def test_logging_output_format_contains_level_and_message(self):
        # Should emit logs with the expected levelname and message included
        logger = get_logger(self.custom_name)
        h = self._get_stream_handler(logger)

        # Redirect the handler's stream to capture output
        buf = StringIO()
        original_stream = getattr(h, "stream", None)
        try:
            h.stream = buf
            test_message = "sample event"
            logger.info(test_message)
            output = buf.getvalue()
            # Check key substrings; avoid asserting on timestamp specifics
            self.assertIn(" - INFO - ", output)
            self.assertIn(test_message, output)
        finally:
            # Restore stream to avoid side effects
            h.stream = original_stream


if __name__ == "__main__":
    unittest.main(verbosity=2)
