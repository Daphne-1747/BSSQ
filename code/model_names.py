"""Display names for model identifiers stored in the forecast archives."""

REPORT_NAME_BY_ARCHIVE_NAME = {
    "HAR-QR": "HAR-DWM",
    "LSTM-QR": "LSTM-L5",
    "LSTM-QR-L10": "LSTM-L10",
    "LSTM-QR-L22": "LSTM-L22",
}


def display_name(source):
    return REPORT_NAME_BY_ARCHIVE_NAME.get(source, source)
