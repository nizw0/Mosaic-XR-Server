import logging

class ColoredFormatter(logging.Formatter):
    """ Custom formatter to add colors to log levels """
    
    COLORS = {
        "DEBUG": "\033[94m",     # Blue
        "INFO": "\033[92m",      # Green
        "WARNING": "\033[93m",   # Yellow
        "ERROR": "\033[91m",     # Red
        "CRITICAL": "\033[95m",  # Magenta
        "RESET": "\033[0m"       # Reset color
    }

    def format(self, record):
        log_color = self.COLORS.get(record.levelname, self.COLORS["RESET"])
        log_message = super().format(record)
        return f"{log_color}{log_message}{self.COLORS['RESET']}"

def get_logger(name="AppLogger", level=logging.DEBUG, log_file="app.log"):
    """ Create a logger with colored console output and file logging """

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False  # Prevent duplicate logging

    # Define log format
    log_format = logging.Formatter("%(asctime)s - [%(levelname)s] - %(message)s")

    # Console Handler (Colored)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(ColoredFormatter("%(asctime)s - [%(levelname)s] - %(message)s"))

    # File Handler (No color)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(log_format)

    # Attach handlers to logger
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    return logger

# Example Usage
if __name__ == "__main__":
    logger = get_logger()

    logger.debug("This is a DEBUG message")
    logger.info("This is an INFO message")
    logger.warning("This is a WARNING message")
    logger.error("This is an ERROR message")
    logger.critical("This is a CRITICAL message")
