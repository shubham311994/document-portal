import uuid
import hashlib
import shutil
import re
from pathlib import Path
from datetime import datetime, timezone
from typing import Iterable, List, Optional, Dict, Any
from utils.model_loader import ModelLoader
from logger.custom_logger import CustomLogger
from exceptions.custom_exception import DocumentPortalException

log = CustomLogger().get_logger(__name__)
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def _generate_session_id(prefix: str = "session") -> str:
    return f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"


def save_uploaded_files(uploaded_files: Iterable, target_dir: Path) -> List[Path]:
    """Save uploaded files to the target directory.

    Args:
        uploaded_files (Iterable): The uploaded files to save.
        target_dir (Path): The directory where the files will be saved.

    Returns:
        List[Path]: The paths of the saved files.
    """
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        saved: List[Path] = []
        for uploaded_file in uploaded_files:
            name = getattr(uploaded_file, "name", "file")
            extension = Path(name).suffix.lower()
            if extension not in SUPPORTED_EXTENSIONS:
                log.warning(f"Unsupported file type: {extension}")
                continue
            safe_name = re.sub(r"[^a-zA-Z0-9_.-]", "_", Path(name).stem).lower()
            fname = f"{safe_name}_{uuid.uuid4().hex[:6]}{extension}"
            fname = f"{uuid.uuid4().hex[:8]}{extension}"
            out = target_dir / fname
            with open(out, "wb") as f:
                if hasattr(uploaded_file, "read"):
                    f.write(uploaded_file.read())
                else:
                    f.write(uploaded_file.getbuffer())
            saved.append(out)
        log.info("File saved for ingestion", upload_name=name, saved_as=str(out))

        return saved

    except Exception as e:
        log.error("Error saving uploaded files", error=str(e))
        raise DocumentPortalException("Failed to save uploaded files") from e
