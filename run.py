from __future__ import annotations

import argparse

from app.config import settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск RAG-ассистента техподдержки")
    parser.add_argument("--host", default=settings.host, help="Адрес (по умолчанию из .env)")
    parser.add_argument("--port", type=int, default=settings.port, help="Порт (по умолчанию из .env)")
    parser.add_argument("--reload", action="store_true", help="Автоперезапуск при изменении кода")
    args = parser.parse_args()

    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "uvicorn не установлен. Выполните: pip install -r requirements.txt"
        ) from exc

    print("=" * 64)
    print(f"  {settings.app_title}")
    print(f"  Продукт: {settings.product_name}")
    print(f"  Интерфейс: http://{args.host}:{args.port}/")
    print(f"  Swagger:   http://{args.host}:{args.port}/api/docs")
    print(f"  База данных: {settings.db_path}")
    print("=" * 64)

    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
