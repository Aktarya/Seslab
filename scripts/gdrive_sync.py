#!/usr/bin/env python3
"""Seslab / Genel Projeler icin sifir-bagimlilikli Google Drive API v3 (OAuth2 drive.file) araci."""

import argparse
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

TOKEN_URL = "https://oauth2.googleapis.com/token"
FILES_URL = "https://www.googleapis.com/drive/v3/files"
UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"
FOLDER_MIME = "application/vnd.google-apps.folder"
CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB (256 KB kati)


class GDriveClient:
    def __init__(self, client_id=None, client_secret=None, refresh_token=None):
        self.client_id = client_id or os.environ.get("GDRIVE_CLIENT_ID", "").strip()
        self.client_secret = client_secret or os.environ.get("GDRIVE_CLIENT_SECRET", "").strip()
        self.refresh_token = refresh_token or os.environ.get("GDRIVE_REFRESH_TOKEN", "").strip()
        if not (self.client_id and self.client_secret and self.refresh_token):
            raise RuntimeError("GDRIVE_CLIENT_ID, GDRIVE_CLIENT_SECRET ve GDRIVE_REFRESH_TOKEN gerekli!")
        self._access_token = None
        self._token_exp = 0.0

    def access_token(self) -> str:
        if self._access_token and time.time() < self._token_exp - 60:
            return self._access_token
        body = urllib.parse.urlencode({
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "refresh_token": self.refresh_token,
            "grant_type": "refresh_token",
        }).encode("utf-8")
        req = urllib.request.Request(
            TOKEN_URL,
            data=body,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                resp = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OAuth token yenileme hatasi ({e.code}): {err_body}") from e
        self._access_token = resp["access_token"]
        self._token_exp = time.time() + float(resp.get("expires_in", 3600))
        return self._access_token

    def _api_json(self, method: str, url: str, payload=None):
        headers = {"Authorization": f"Bearer {self.access_token()}"}
        data = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json; charset=utf-8"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
                return json.loads(raw.decode("utf-8")) if raw else {}
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Drive API hatasi ({method} {e.code}): {err_body}") from e

    def find_item(self, name: str, parent_id: str = "root", is_folder: bool = None):
        esc_name = name.replace("\\", "\\\\").replace("'", "\\'")
        q_parts = [f"name = '{esc_name}'", f"'{parent_id}' in parents", "trashed = false"]
        if is_folder is True:
            q_parts.append(f"mimeType = '{FOLDER_MIME}'")
        elif is_folder is False:
            q_parts.append(f"mimeType != '{FOLDER_MIME}'")
        q = " and ".join(q_parts)
        url = f"{FILES_URL}?q={urllib.parse.quote(q)}&fields=files(id,name,size,mimeType,modifiedTime,webViewLink)&pageSize=10"
        files = self._api_json("GET", url).get("files", [])
        return files[0] if files else None

    def ensure_folder(self, remote_dir: str) -> str:
        parts = [p.strip() for p in remote_dir.strip("/").split("/") if p.strip()]
        parent_id = "root"
        for part in parts:
            existing = self.find_item(part, parent_id=parent_id, is_folder=True)
            if existing:
                parent_id = existing["id"]
            else:
                created = self._api_json(
                    "POST",
                    f"{FILES_URL}?fields=id,name",
                    {"name": part, "mimeType": FOLDER_MIME, "parents": [parent_id]},
                )
                parent_id = created["id"]
        return parent_id

    def list_dir(self, remote_dir: str):
        folder_id = self.ensure_folder(remote_dir)
        q = f"'{folder_id}' in parents and trashed = false"
        url = f"{FILES_URL}?q={urllib.parse.quote(q)}&fields=files(id,name,size,mimeType,modifiedTime,webViewLink)&pageSize=100"
        return self._api_json("GET", url).get("files", [])

    def upload_file(self, local_path: str, remote_dir: str, remote_name: str = None):
        if not os.path.isfile(local_path):
            raise FileNotFoundError(local_path)
        name = remote_name or os.path.basename(local_path)
        size = os.path.getsize(local_path)
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        folder_id = self.ensure_folder(remote_dir)
        existing = self.find_item(name, parent_id=folder_id, is_folder=False)

        if existing:
            init_url = f"{UPLOAD_URL}/{existing['id']}?uploadType=resumable&fields=id,name,size,webViewLink"
            init_method = "PATCH"
            meta = {"name": name}
        else:
            init_url = f"{UPLOAD_URL}?uploadType=resumable&fields=id,name,size,webViewLink"
            init_method = "POST"
            meta = {"name": name, "parents": [folder_id]}

        meta_bytes = json.dumps(meta).encode("utf-8")
        init_req = urllib.request.Request(
            init_url,
            data=meta_bytes,
            headers={
                "Authorization": f"Bearer {self.access_token()}",
                "Content-Type": "application/json; charset=utf-8",
                "X-Upload-Content-Type": mime,
                "X-Upload-Content-Length": str(size),
            },
            method=init_method,
        )
        with urllib.request.urlopen(init_req, timeout=60) as r:
            session_uri = r.headers.get("Location")
        if not session_uri:
            raise RuntimeError("Resumable upload Location header alinamadi!")

        if size == 0:
            req = urllib.request.Request(
                session_uri,
                data=b"",
                headers={"Content-Length": "0", "Content-Type": mime},
                method="PUT",
            )
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))

        offset = 0
        with open(local_path, "rb") as f:
            while offset < size:
                chunk = f.read(CHUNK_SIZE)
                end = offset + len(chunk) - 1
                headers = {
                    "Content-Length": str(len(chunk)),
                    "Content-Type": mime,
                    "Content-Range": f"bytes {offset}-{end}/{size}",
                }
                req = urllib.request.Request(session_uri, data=chunk, headers=headers, method="PUT")
                try:
                    with urllib.request.urlopen(req, timeout=300) as r:
                        if r.status in (200, 201):
                            return json.loads(r.read().decode("utf-8"))
                except urllib.error.HTTPError as e:
                    if e.code == 308:
                        offset = end + 1
                        continue
                    err_body = e.read().decode("utf-8", errors="replace")
                    raise RuntimeError(f"Chunk yukleme hatasi ({e.code}): {err_body}") from e
                offset = end + 1
        raise RuntimeError("Upload beklenmedik sekilde sonlandi.")

    def download_file(self, remote_dir: str, remote_name: str, local_path: str):
        folder_id = self.ensure_folder(remote_dir)
        item = self.find_item(remote_name, parent_id=folder_id, is_folder=False)
        if not item:
            raise FileNotFoundError(f"Drive'da bulunamadi: {remote_dir}/{remote_name}")
        url = f"{FILES_URL}/{item['id']}?alt=media"
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {self.access_token()}"})
        os.makedirs(os.path.dirname(os.path.abspath(local_path)), exist_ok=True)
        with urllib.request.urlopen(req, timeout=300) as r, open(local_path, "wb") as out:
            while True:
                buf = r.read(1024 * 1024)
                if not buf:
                    break
                out.write(buf)
        return item

    def delete_file(self, remote_dir: str, remote_name: str):
        folder_id = self.ensure_folder(remote_dir)
        item = self.find_item(remote_name, parent_id=folder_id, is_folder=False)
        if not item:
            return False
        self._api_json("DELETE", f"{FILES_URL}/{item['id']}")
        return True


def main():
    p = argparse.ArgumentParser(description="Google Drive API v3 (OAuth2 drive.file) sync araci")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_up = sub.add_parser("upload")
    p_up.add_argument("--local", required=True)
    p_up.add_argument("--remote-dir", required=True)
    p_up.add_argument("--name", default=None)

    p_dl = sub.add_parser("download")
    p_dl.add_argument("--remote-dir", required=True)
    p_dl.add_argument("--name", required=True)
    p_dl.add_argument("--local", required=True)

    p_ls = sub.add_parser("list")
    p_ls.add_argument("--remote-dir", required=True)

    p_rm = sub.add_parser("delete")
    p_rm.add_argument("--remote-dir", required=True)
    p_rm.add_argument("--name", required=True)

    p_mk = sub.add_parser("mkdir")
    p_mk.add_argument("--remote-dir", required=True)

    args = p.parse_args()
    client = GDriveClient()

    if args.cmd == "upload":
        res = client.upload_file(args.local, args.remote_dir, args.name)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "download":
        res = client.download_file(args.remote_dir, args.name, args.local)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "list":
        res = client.list_dir(args.remote_dir)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "delete":
        ok = client.delete_file(args.remote_dir, args.name)
        print(json.dumps({"deleted": ok}, ensure_ascii=False))
    elif args.cmd == "mkdir":
        fid = client.ensure_folder(args.remote_dir)
        print(json.dumps({"folder_id": fid, "remote_dir": args.remote_dir}, ensure_ascii=False))


if __name__ == "__main__":
    main()
