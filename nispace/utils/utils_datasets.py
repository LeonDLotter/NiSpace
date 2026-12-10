import os
import logging
from contextlib import contextmanager
from pathlib import Path
import shutil
from threading import local
import requests
import numpy as np
import tempfile
import uuid
import hashlib

from typing import Literal, Union

lgr = logging.getLogger(__name__)

from neuromaps.datasets import fetch_annotation

from nispace.io import read_json

datalib_dir = Path(__file__).parent.parent / "datalib"
hash_lib = read_json(datalib_dir / "file_hashes.json")

from nispace.config import DATA_REPO, DATA_REPO_COMMIT


@contextmanager
def _atomic_destination(path):
    """
    Write a file to a temporary path and move it to `path` only when writing succeeded.

    The temporary file sits in the same directory, so the final ``os.replace`` is atomic:
    `path` either keeps its previous state (missing or the old file) or holds the complete
    new file, never a partial one. This protects the data cache against interrupted
    downloads, and parallel processes that fetch the same file do not corrupt it.

    Parameters
    ----------
    path : str or os.PathLike
        Final destination file path; its directory must exist.

    Yields
    ------
    Path
        Temporary path to write to.
    """
    path = Path(path)
    # a unique name instead of tempfile.mkstemp, which would create the file with mode 0600:
    # the cached file gets the same default permissions as before
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.part"
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _check_hash(local: Union[str, Path], remote: Union[str, Path] = None) -> bool:
    
    # hash of local file
    hash_local = calculate_sha256_hash(local)
    
    # hash of remote file
    if remote is None:
        remote = local
    remote = str(remote)
    if remote not in hash_lib:
        raise ValueError(f"Hash not found for {remote}. Problem with nispace updating?")
    hash_remote = hash_lib[remote]
    
    # compare hashes
    if hash_local == hash_remote:
        return True
    else:
        lgr.debug(f"Hash mismatch: {local} -> {hash_local} != {remote} -> {hash_remote}")
        return False
     
    
def download(url, path=None, headers=None, suffix=""):
    """
    Stream-download a file from a URL.

    Parameters
    ----------
    url : str
        URL to download from.
    path : str or os.PathLike, optional
        Destination file path. If not given, saved under a temp directory using
        the URL's basename (plus `suffix`).
    headers : dict, optional
        HTTP headers to send with the request (e.g. an ``Authorization`` token).
    suffix : str, default ""
        Appended to the auto-derived filename when `path` is not given.

    Returns
    -------
    Path
        Path to the downloaded file.
    """
    from urllib.parse import urlparse
    r = requests.get(url, headers=headers, stream=True)
    r.raise_for_status()
    if path is None:
        name = Path(urlparse(url).path).name
        path = Path(tempfile.gettempdir()) / (name + suffix)
    with _atomic_destination(path) as tmp, open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
    return Path(path)


def download_file(host: Literal["url", "github", "github-nispace", "osf", "neuromaps"] = "url",
                  remote: Union[str, Path, tuple[str, str], tuple[str, str, str]] = None,
                  save_path: Union[str, Path] = None):
    """
    Download a single file from one of several supported hosts.

    Dispatches to the right download mechanism based on `host`; used internally
    by :func:`get_file` as the actual download backend for every dataset host
    NiSpace supports.

    Parameters
    ----------
    host : {"url", "github", "github-nispace", "osf", "neuromaps"}, default "url"
        Which download mechanism/source to use.
    remote : str, os.PathLike, or tuple, required
        The remote file identifier; shape depends on `host`:

        - ``"url"``: a full URL string/path.
        - ``"github"``: ``(repo, branch, path)`` — any public GitHub repo.
        - ``"github-nispace"``: a path string within the NiSpace-data repo
          (repo/commit taken from :mod:`nispace.config`).
        - ``"osf"``: ``(osf_repo, osf_id)`` for a public OSF file, downloaded
          directly via the ``files.osf.io`` URL.
        - ``"neuromaps"``: ``(source, tracer, space)`` or ``(source, tracer, space, hemi)``,
          forwarded to ``neuromaps.datasets.fetch_annotation``.
    save_path : str, os.PathLike, or "cwd", optional
        Local destination. A directory path is combined with the remote file's
        basename. ``"cwd"`` uses the current working directory. If not given,
        defaults to a temp directory (ignored for `host="neuromaps"`, which
        requires an explicit `save_path`).

    Returns
    -------
    Path
        Path to the downloaded (or copied, for `host="neuromaps"`) file.

    Raises
    ------
    ValueError
        If `host` is not one of the supported values, or `remote` is missing/malformed
        for the given `host`.
    """
    # errors
    hosts_avail = ["url", "github", "github-nispace", "osf", "neuromaps"]
    if host not in hosts_avail:
        raise ValueError(f"'host' must be one of {hosts_avail}; not '{host}'.")
    if remote is not None:
        if isinstance(remote, (str, Path)):
            if str(remote).lower() in ["", "none"]:
                raise ValueError(f"'remote' must be provided.")
        elif isinstance(remote, (tuple, list)):
            if any(v is None for v in remote) or any(v in ["", "none"] for v in remote):
                raise ValueError(f"'remote' must not contain None or empty strings.")
        else:
            raise ValueError(f"'remote' must be str, Path, or tuple of str/Paths; not '{remote}'.")
    else:
        raise ValueError("'remote' must be provided.")
    if host == "url":
        if not isinstance(remote, (str, Path)):
            raise ValueError("'remote' must be a string or pathlib.Path for url")
        else:
            remote = Path(remote)
    elif host == "github":
        if not isinstance(remote, (tuple, list)):
            raise ValueError("'remote' must be a tuple of (repo, branch, path) for github")
        else:
            repo, branch, path = remote
            remote = Path(path)
    elif host == "github-nispace":
        if not isinstance(remote, str):
            raise ValueError("'remote' must be a string for github-nispace (path in NiSpace-data repo)")
        else:
            remote = Path(remote)
    elif host == "osf":
        if not isinstance(remote, (tuple, list)):
            raise ValueError("'remote' must be a tuple of (osf_repo, osf_id) for osf")
        else:
            osf_repo, osf_id = remote
            remote = Path(osf_id)
    elif host == "neuromaps":
        if not isinstance(remote, (tuple, list)):
            raise ValueError("'remote' must be a tuple of (source, tracer, space, "
                             "{hemi: 'L' or 'R' if surface space}) for neuromaps")
        else:
            if len(remote) == 3:
                remote = (remote[0], remote[1], remote[2], None)
            source, tracer, space, hemi = remote
           
    if host != "neuromaps":
        
        # save path
        if isinstance(save_path, (str, Path)):
            save_path = Path(save_path)
            if save_path.is_dir():
                save_path = save_path / Path(remote).name
        elif save_path == "cwd":
            save_path = Path.cwd() / Path(remote).name
        elif save_path is None:
            save_path = Path(tempfile.gettempdir()) / Path(remote).name
        else:
            raise ValueError("'save_path' must be a string, pathlib.Path, or 'cwd'")
        
        # get url
        if host == "url":
            url = remote.as_posix().replace("https:/", "https://").replace("http:/", "http://")  
        elif host == "github":
            url = f"https://raw.githubusercontent.com/{repo}/{branch}/{remote.as_posix()}"
        elif host == "github-nispace":
            url = f"https://raw.githubusercontent.com/{DATA_REPO}/{DATA_REPO_COMMIT}/{remote.as_posix()}"                
        elif host == "osf":
            url = f"https://files.osf.io/v1/resources/{osf_repo}/providers/osfstorage/{osf_id}"
    
        # download
        return download(url, save_path)
            
    else:
        path = fetch_annotation(source=source, desc=tracer, space=space, hemi=hemi)
        # should be a string or pathlib.Path
        if isinstance(path, (str, Path)):
            with _atomic_destination(save_path) as tmp:
                shutil.copy(path, tmp)
            return Path(save_path)
        else: 
            raise ValueError(f"Unexpected neuromaps output for "
                             f"source={source}, desc={tracer}, space={space}, hemi={hemi}: {path}")


def _get_file_ext(remote):
    remote = str(remote)
    gz = ".gz" if remote.endswith(".gz") else ""
    gii_extra = ""
    for s in [".func.", ".shape.", ".label.", ".surf."]:
        if s in remote:
            gii_extra = s[1:]
            break
    ext_nogz = remote.replace(gii_extra, "").replace(gz, "").split(".")[-1]
    return f"{gii_extra}{ext_nogz}{gz}"


# metadata keys of datalib file entries ({"host", "remote", ...}) that get_file() does not use
_DATALIB_ENTRY_METADATA = frozenset({"citations", "description", "license"})


def get_file(local_path, host, remote,
             ext=None,
             hash_check=True,
             overwrite=False,
             **entry_metadata):
    """
    Return a local, up-to-date copy of a remote file, downloading only if needed.

    This is the caching entry point used throughout :mod:`nispace.datasets` for
    every remote file lookup — it downloads via :func:`download_file` only when
    the local file is missing, stale (per `hash_check`), or `overwrite=True`.

    Parameters
    ----------
    local_path : str or os.PathLike
        Local destination path. If its filename contains the literal placeholder
        ``"%s"``, it is filled in with the extension inferred from `remote`
        (via an internal helper) when `ext` is not given.
    host : str
        Download host; forwarded to :func:`download_file` (see its docstring for
        the supported values and corresponding `remote` shapes).
    remote : str, os.PathLike, or tuple
        Remote file identifier; forwarded to :func:`download_file`.
    ext : str, optional
        File extension to use for `local_path` instead of the inferred one.
    hash_check : bool, default True
        If True and `host="github-nispace"`, re-download when the local file's
        SHA-256 hash no longer matches the hash recorded in NiSpace's data-library
        hash file (i.e. the remote file was updated upstream). Ignored for other
        hosts, for which no reference hash is available.
    overwrite : bool, default False
        If True, always re-download regardless of whether the local file exists
        or matches its hash.
    **entry_metadata
        Metadata keys of a datalib file entry (``citations``, ``description``,
        ``license``), so callers can spread the entry dict. Any other key raises
        ``TypeError``.

    Returns
    -------
    Path
        Path to the (now-local) file.

    Raises
    ------
    ValueError
        If `local_path` points to an existing directory.
    """
    from .utils import _check_kwargs
    _check_kwargs(lgr, entry_metadata, _DATALIB_ENTRY_METADATA, "get_file()",
                  signature=["ext", "hash_check", "overwrite"])
    # local path
    local_path = Path(local_path)
    # infer file extension if necessary
    if local_path.name.endswith(".%s") and not ext:
        ext = _get_file_ext(remote)
        local_path = local_path.parent / (local_path.name % ext)
    elif ext:
        local_path = local_path.parent / (local_path.stem + f".{ext.lstrip('.')}")
    # check if directory
    if local_path.is_dir():
        raise ValueError(f"'local_path' must be a file path, not a directory path: '{local_path}'.")
    
    redownload = False
    msg = "Downloading"
    # download always if overwrite is enabled
    if overwrite:
        redownload = True
    else:
        # download if not exists
        if not local_path.exists():
            redownload = True
        # download if hash check is enabled and hash is different
        else:
            # check hash, this is only possible with github-nispace
            if hash_check and host == "github-nispace":
                if not _check_hash(local_path, remote):
                    redownload = True
                    msg = "Updating"
    
    # download if not exists or overwriting
    if redownload:
        
        print(f"{msg} {local_path.resolve()}")
        # exist_ok: another process may create the directory at the same time
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = download_file(host, remote, save_path=local_path)

        # save
        #shutil.copy(tmp_path, local_path)
        #tmp_path.unlink()
            
    return local_path


def calculate_md5_hash(file_path):
    """Calculate the MD5 hash of a file."""
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()

def calculate_sha256_hash(file_path):
    """Calculate the SHA-256 hash of a file."""
    hash_sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_sha256.update(chunk)
    return hash_sha256.hexdigest()

