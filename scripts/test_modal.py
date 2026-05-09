"""
Modal'a deploy edilmis gravity-image-ai endpoint'ine tek istek atip
performansi olcen yardimci script.

Frontend ve backend calisiyor olmasi gerekmez — dogrudan Modal endpoint'ine vurur.

Kullanim:
    # 1. Once Modal'a deploy et:
    #    modal deploy modal_app.py
    # 2. Modal CLI'in verdigi URL'i ve INTERNAL_AUTH_TOKEN'i kopyala.
    # 3. Calistir:
    python scripts/test_modal.py \\
        --url https://USERNAME--gravity-image-ai-fluxservice-fastapi-app.modal.run \\
        --token YOUR_INTERNAL_AUTH_TOKEN \\
        --prompt "A red leather handbag on a marble surface, studio lighting" \\
        --variants 1 \\
        --aspect 1:1 \\
        --output-dir ./out

Raporlanan metrikler:
    - /healthz cevap suresi (cold/warm farki burada belli olur)
    - /generate uctan-uca sure
    - Variant sayisi vs sure (paralelden cok serial)
    - Resmi diske base64'ten decode ederek kaydeder
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional
from urllib import error as urlerror
from urllib import request as urlrequest


def _http_request(
    method: str,
    url: str,
    *,
    headers: Optional[dict] = None,
    body: Optional[dict] = None,
    timeout: float = 600.0,
) -> tuple[int, dict, float]:
    """
    Minimal HTTP client (stdlib) — requests dependency yaratmamak icin.

    Returns:
        (status_code, response_json, elapsed_seconds)
    """
    headers = dict(headers or {})
    data: Optional[bytes] = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urlrequest.Request(url, data=data, headers=headers, method=method)

    started = time.perf_counter()
    try:
        with urlrequest.urlopen(req, timeout=timeout) as resp:
            payload = resp.read()
            elapsed = time.perf_counter() - started
            try:
                parsed = json.loads(payload.decode("utf-8")) if payload else {}
            except json.JSONDecodeError:
                parsed = {"_raw": payload[:200].decode("utf-8", errors="replace")}
            return resp.getcode(), parsed, elapsed
    except urlerror.HTTPError as e:
        elapsed = time.perf_counter() - started
        body_bytes = e.read() or b""
        try:
            parsed = json.loads(body_bytes.decode("utf-8"))
        except json.JSONDecodeError:
            parsed = {"_raw": body_bytes[:200].decode("utf-8", errors="replace")}
        return e.code, parsed, elapsed


def check_health(base_url: str) -> None:
    print(f"\n[1/2] /healthz kontrol -> {base_url}/healthz")
    print("    NOT: Cold start'ta Modal HTTP'yi @modal.enter bitene kadar")
    print("    bekletir (model indirme/load). Ilk cagrida 3-5dk surebilir.")
    # 600sn = /generate ile ayni; cold start'ta Modal trafic'i blokluyor
    code, body, elapsed = _http_request("GET", f"{base_url}/healthz", timeout=600.0)
    print(f"    status={code}  elapsed={elapsed:.2f}s")
    print(f"    body  ={json.dumps(body, ensure_ascii=False)}")
    if code != 200:
        print(f"    HATA: /healthz {code} dondu, devam ediyoruz ama dikkat.")
    elif not body.get("pipeline_ready"):
        print(
            "    UYARI: pipeline_ready=false. Model hala yukleniyor olabilir; "
            "ilk /generate cagrisi yine de bekleyecek (Modal @modal.enter normalde "
            "bunun olmasini engeller)."
        )


def generate(
    base_url: str,
    token: str,
    prompt: str,
    variants: int,
    aspect: str,
    seed: Optional[int],
    output_dir: Path,
) -> None:
    print(f"\n[2/2] POST /generate (variants={variants}, aspect={aspect})")
    print(f"    prompt = {prompt!r}")

    code, body, elapsed = _http_request(
        "POST",
        f"{base_url}/generate",
        headers={"Authorization": f"Bearer {token}"},
        body={
            "prompt": prompt,
            "variantCount": variants,
            "aspectRatio": aspect,
            **({"seed": seed} if seed is not None else {}),
        },
        timeout=600.0,
    )
    print(f"    status={code}  elapsed={elapsed:.2f}s")

    if code != 200:
        print(f"    HATA: response = {json.dumps(body, ensure_ascii=False, indent=2)}")
        sys.exit(1)

    job_id = body.get("jobId", "?")
    results = body.get("results") or []
    print(
        f"    OK  jobId={job_id}  variant_count={len(results)}  "
        f"sure/variant ~ {elapsed / max(len(results), 1):.2f}s"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for idx, r in enumerate(results):
        b64 = r.get("imageBase64") or ""
        if not b64:
            print(f"    !! variant {idx}: imageBase64 yok, atlandi")
            continue
        png_bytes = base64.b64decode(b64)
        path = output_dir / f"flux_{job_id[:8]}_{idx}.png"
        path.write_bytes(png_bytes)
        size_kb = len(png_bytes) / 1024
        w, h = r.get("width", "?"), r.get("height", "?")
        print(f"    -> kaydedildi: {path}  ({w}x{h}, {size_kb:.0f} KB)")
        saved.append(path)

    if saved:
        print(f"\nToplam {len(saved)} gorsel kaydedildi: {output_dir.resolve()}")


def main() -> None:
    p = argparse.ArgumentParser(description="Modal FLUX endpoint perf tester")
    p.add_argument(
        "--url",
        required=True,
        help="Modal deploy URL (sondaki /'siz). Ornek: https://...-fastapi-app.modal.run",
    )
    p.add_argument(
        "--token",
        default=os.environ.get("INTERNAL_AUTH_TOKEN", ""),
        help="INTERNAL_AUTH_TOKEN (env'den de alinabilir)",
    )
    p.add_argument(
        "--prompt",
        default="A red leather handbag on a marble surface, studio product photography, soft lighting",
        help="FLUX prompt (EN onerilir)",
    )
    p.add_argument(
        "--variants",
        type=int,
        default=1,
        choices=[1, 2, 3, 4],
        help="Variant sayisi (1-4)",
    )
    p.add_argument(
        "--aspect",
        default="1:1",
        choices=["1:1", "4:5", "5:4", "9:16", "16:9"],
        help="En-boy orani",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Reproducible seed (opsiyonel)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./out"),
        help="Uretilen PNG'lerin kaydedilecegi dizin",
    )
    p.add_argument(
        "--skip-health",
        action="store_true",
        help="/healthz adimini atla (dogrudan /generate vur)",
    )
    args = p.parse_args()

    if not args.token:
        print(
            "HATA: --token verilmedi ve INTERNAL_AUTH_TOKEN env var'i yok.",
            file=sys.stderr,
        )
        sys.exit(2)

    base = args.url.rstrip("/")

    print("=" * 70)
    print("Gravity Image AI — Modal endpoint tek istek perf testi")
    print(f"Endpoint: {base}")
    print("=" * 70)

    if not args.skip_health:
        check_health(base)

    generate(
        base,
        args.token,
        args.prompt,
        args.variants,
        args.aspect,
        args.seed,
        args.output_dir,
    )


if __name__ == "__main__":
    main()
