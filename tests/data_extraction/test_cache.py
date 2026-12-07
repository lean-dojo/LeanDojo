# test for cache manager
import io
import tarfile
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from git import Repo
import lean_dojo.data_extraction.cache as cache_mod
from lean_dojo.data_extraction.cache import Cache, cache
from lean_dojo.utils import working_directory


def test_local_repo_cache(lean4_example_url, example_commit_hash):
    # Note: The `git.Repo` requires the local repo to be cloned in a directory
    # all cached repos are stored in CACHE_DIR/repos
    prefix = "repos"
    repo_name = "lean4-example"
    with working_directory() as tmp_dir:
        repo = Repo.clone_from(lean4_example_url, repo_name)
        repo.git.checkout(example_commit_hash)
        local_dir = tmp_dir / repo_name
        rel_cache_dir = (
            prefix / Path(f"gitpython-{repo_name}-{example_commit_hash}") / repo_name
        )
        cache.store(local_dir, rel_cache_dir)
    # get the cache
    repo_cache_dir = cache.get(rel_cache_dir)
    assert repo_cache_dir is not None


def test_remote_repo_cache_uses_posix_url_paths(monkeypatch):
    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        serve_dir = tmp_path / "serve"
        tar_rel = Path("repos/org-demo-0123456789abcdef0123456789abcdef01234567.tar.gz")
        tar_path = serve_dir / tar_rel
        tar_path.parent.mkdir(parents=True, exist_ok=True)

        with tarfile.open(tar_path, "w:gz") as tar:
            data = b"-- cached lean file\n"
            info = tarfile.TarInfo(
                "repos/org-demo-0123456789abcdef0123456789abcdef01234567/demo/Main.lean"
            )
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))

        seen_paths = []

        class RecordingHandler(SimpleHTTPRequestHandler):
            def do_GET(self):
                seen_paths.append(self.path)
                super().do_GET()

            def log_message(self, format, *args):
                pass

        handler = partial(RecordingHandler, directory=str(serve_dir))
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = server.server_address
            monkeypatch.setattr(cache_mod, "DISABLE_REMOTE_CACHE", False)
            monkeypatch.setattr(cache_mod, "REMOTE_CACHE_URL", f"http://{host}:{port}")
            local_cache = Cache(tmp_path / "cache")
            rel_cache_dir = (
                Path("repos")
                / "org-demo-0123456789abcdef0123456789abcdef01234567"
                / "demo"
            )
            cached = local_cache.get(rel_cache_dir)
            assert cached is not None
            assert (cached / "Main.lean").exists()
            assert seen_paths, "Expected HTTP GET against remote cache"
            assert all("\\" not in p for p in seen_paths)
            assert (
                seen_paths[0]
                == "/repos/org-demo-0123456789abcdef0123456789abcdef01234567.tar.gz"
            )
        finally:
            server.shutdown()
            server.server_close()
