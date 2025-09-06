from datetime import datetime
import logging
import os

import structlog


class CustomLogger:
    """Custom logger class for the application."""

    def __init__(self, log_dir="logs"):
        """Initialise the CustomLogger class object with required objects and variables."""
        # ensure logs directory exists
        self.logs_dir = os.path.join(os.getcwd(), log_dir)
        os.makedirs(self.logs_dir, exist_ok=True)

        # create timestamped log file name
        log_file = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"
        self.log_file_path = os.path.join(self.logs_dir, log_file)

    def get_logger(self, name=__file__):
        """Get a structured logger instance."""
        # ensure the logger name is just the base name of the file
        logger_name = os.path.basename(name)

        # configure the logging handler for file
        file_handler = logging.FileHandler(self.log_file_path)
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter("%(message)s"))

        # configure the logging handler for console output
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(logging.Formatter("%(message)s"))

        # configure logger with handlers
        logging.basicConfig(
            format="%(message)s",
            level=logging.INFO,
            handlers=[file_handler, console_handler],
        )

        # configure structlog for structured logging
        structlog.configure(
            processors=[
                structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp"),
                structlog.processors.add_log_level,
                structlog.processors.EventRenamer(to="event"),
                structlog.processors.JSONRenderer(),
            ],
            logger_factory=structlog.stdlib.LoggerFactory(),
            cache_logger_on_first_use=True,
        )

        return structlog.getLogger(logger_name)


# Example usage
if __name__ == "__main__":
    logger = CustomLogger().get_logger(__file__)
    logger.info("Custom Logger is initialised")
    logger.info("User uploaded a file", user_id=123, file_name="example.pdf")
    logger.error("Failed to process PDF", error="File not found", user_id=123)
