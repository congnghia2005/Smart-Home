"""Ứng dụng ASGI gốc (backend.main:app): FastAPI + Lifespan + 11 Routers + Mount Socket.IO."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from slowapi.errors import RateLimitExceeded
import socketio
from starlette.exceptions import HTTPException as StarletteHTTPException

from agent.pipeline import SmartHomePipeline
from backend.core.config import get_settings
from backend.core.database import init_db
from backend.core.rate_limit import limiter
from backend.core.responses import AppException, error_response
from backend.core.socket_manager import sio, socket_manager
from backend.routers import (
    alarm_routers,
    auth_routers,
    bulk_routers,
    context_routers,
    control_routers,
    health_routers,
    schedule_routers,
    sensor_routers,
    status_routers,
    voice_routers,
    weather_routers,
)
from backend.services.home_service import BackendHomeService
from backend.services.mqtt_service import mqtt_service
from backend.workers.worker import worker_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("backend.main")


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Quản lý vòng đời khởi động & đóng kết nối sạch cho toàn bộ hệ thống (--workers 1)."""
    cfg = get_settings()
    main_loop = asyncio.get_running_loop()
    socket_manager.bind_loop(main_loop)

    # 1. Kiểm tra SQL Server & Seed 4 phòng + 12 thiết bị + Admin
    await asyncio.to_thread(init_db)
    print("[LIFESPAN] Database verified & seeded on Microsoft SQL Server", flush=True)

    # 2. Kết nối Mosquitto MQTT
    mqtt_ok = await asyncio.to_thread(mqtt_service.start)
    if mqtt_ok:
        print("[LIFESPAN] MQTT connected", flush=True)
    else:
        print("[LIFESPAN] WARNING: MQTT broker not reachable yet (auto-reconnect active)", flush=True)

    # 3. Khởi chạy 3 background workers (schedule_worker, buzzer_alarm_worker, cleanup_worker)
    worker_manager.start()
    print("[LIFESPAN] 3 workers started", flush=True)

    # 4. Dependency Injection: BackendHomeService(HomeActionPort) -> SmartHomePipeline + Warm-up
    home_service = BackendHomeService(mqtt_service)
    pipeline = SmartHomePipeline(
        home_port=home_service,
        voice_door_pin=cfg.VOICE_DOOR_PIN.get_secret_value(),
        nlg_mode=cfg.NLG_MODE,
        nlu_threshold=cfg.NLU_THRESHOLD,
    )
    fastapi_app.state.home_service = home_service
    fastapi_app.state.pipeline = pipeline
    await asyncio.to_thread(pipeline.warmup)
    print("[LIFESPAN] AI warmup completed", flush=True)

    try:
        yield
    finally:
        worker_manager.stop()
        pipeline.shutdown()
        mqtt_service.stop()
        socket_manager.clear_loop()
        print("[LIFESPAN] Clean shutdown completed", flush=True)


settings = get_settings()

# Ẩn hoàn toàn /docs, /redoc và /openapi.json khi APP_ENV=production
app = FastAPI(
    title="Vietnamese Voice Smart Home IoT API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
)

app.state.limiter = limiter
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================================
# GLOBAL EXCEPTION HANDLERS (Chuẩn hóa 100% về phong bì JSON CONTRACT.md)
# =====================================================================
@app.exception_handler(AppException)
async def handle_app_exception(_request: Request, exc: AppException):
    return error_response(
        status_code=exc.status_code,
        error_code=exc.error_code,
        message=exc.message,
        data=exc.data,
    )


@app.exception_handler(RateLimitExceeded)
async def handle_rate_limit_exceeded(_request: Request, _exc: RateLimitExceeded):
    return error_response(
        status_code=429,
        error_code="RATE_LIMITED",
        message="Bạn đã gửi quá nhiều yêu cầu. Vui lòng thử lại sau ít phút.",
    )


@app.exception_handler(RequestValidationError)
async def handle_validation_error(_request: Request, exc: RequestValidationError):
    first_msg = "Dữ liệu đầu vào không hợp lệ."
    errors = exc.errors()
    if errors:
        loc = ".".join(str(x) for x in errors[0].get("loc", []) if x != "body")
        msg = errors[0].get("msg", first_msg)
        first_msg = f"Trường '{loc}': {msg}" if loc else msg
    return error_response(
        status_code=400,
        error_code="VALIDATION_ERROR",
        message=first_msg,
    )


@app.exception_handler(StarletteHTTPException)
async def handle_starlette_http_exception(_request: Request, exc: StarletteHTTPException):
    code_map = {
        401: "UNAUTHORIZED",
        403: "FORBIDDEN",
        404: "NOT_FOUND",
        409: "CONFLICT",
        413: "AUDIO_TOO_LARGE",
        429: "RATE_LIMITED",
        503: "ESP32_OFFLINE",
        504: "ESP32_ACK_TIMEOUT",
    }
    return error_response(
        status_code=exc.status_code,
        error_code=code_map.get(exc.status_code, "INTERNAL_ERROR"),
        message=str(exc.detail),
    )


@app.exception_handler(Exception)
async def handle_unexpected_exception(_request: Request, exc: Exception):
    logger.exception("Unhandled server exception: %s", exc)
    return error_response(
        status_code=500,
        error_code="INTERNAL_ERROR",
        message="Lỗi hệ thống nội bộ.",
    )


# =====================================================================
# ĐĂNG KÝ ĐỦ 11 NHÓM ROUTERS
# =====================================================================
app.include_router(health_routers.router)
app.include_router(auth_routers.router)
app.include_router(status_routers.router)
app.include_router(control_routers.router)
app.include_router(bulk_routers.router)
app.include_router(sensor_routers.router)
app.include_router(schedule_routers.router)
app.include_router(alarm_routers.router)
app.include_router(voice_routers.router)
app.include_router(context_routers.router)
app.include_router(weather_routers.router)

# Mount Socket.IO dưới /socket.io để giữ nguyên backend.main:app làm ASGI gốc chạy lifespan 100%
app.mount("/socket.io", socketio.ASGIApp(sio, socketio_path=""))
