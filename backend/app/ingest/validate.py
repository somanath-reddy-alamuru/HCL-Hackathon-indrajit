"""Safe PDF validation: extension, magic bytes, size, page count, readability."""
import fitz  # PyMuPDF

from .. import config


class InvalidUpload(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def validate_pdf_bytes(filename: str, data: bytes) -> int:
    """Raise InvalidUpload if the file is not an acceptable PDF. Returns the page count."""
    if not filename.lower().endswith(".pdf"):
        raise InvalidUpload("unsupported_type", "Only PDF files are accepted.", 415)
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise InvalidUpload("too_large", f"File is larger than {config.MAX_UPLOAD_MB} MB.", 413)
    if not data.startswith(b"%PDF"):
        raise InvalidUpload("invalid_pdf", "The file is not a valid PDF.")
    try:
        with fitz.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass:
                raise InvalidUpload("invalid_pdf", "Password-protected PDFs are not supported.")
            pages = doc.page_count
    except InvalidUpload:
        raise
    except Exception:
        raise InvalidUpload("invalid_pdf", "The PDF could not be opened.")
    if pages == 0:
        raise InvalidUpload("invalid_pdf", "The PDF has no pages.")
    if pages > config.MAX_PAGES:
        raise InvalidUpload("too_large", f"The PDF has more than {config.MAX_PAGES} pages.", 413)
    return pages
