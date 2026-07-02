"""
ble_receiver.py — Dual-IMU BLE client for NanoArm-Upper and NanoArm-Forearm.

Uses bleak (async). Connects to BOTH Arduinos concurrently, parses 20-byte
packets (<I4f = uint32 millis + 4 float32 quaternion), keeps a ring buffer
per sensor, yields time-aligned (q_upper, q_lower) pairs via nearest-
neighbor matching with a 20 ms tolerance.

Auto-reconnects on drop with capped exponential backoff (1, 2, 4, 8 s cap).

Standalone test:
    python ble_receiver.py

Programmatic use:
    rx = BLEReceiver()
    await rx.start()
    async for ts_ms, q_upper, q_lower in rx.stream_aligned(rate_hz=50):
        ...
"""
from __future__ import annotations

import asyncio
import logging
import struct
import time
from collections import deque
from dataclasses import dataclass
from typing import AsyncIterator, Deque, Optional, Tuple

import numpy as np
from bleak import BleakClient, BleakScanner
from bleak.backends.device import BLEDevice
from bleak.backends.scanner import AdvertisementData


# =========================================================================
# UUIDs — these MUST match the Arduino sketch (NanoArm_IMU.ino)
# =========================================================================
UPPER_SVC = "19b10000-e8f2-537e-4f6c-d104768a1214"
UPPER_CHR = "19b10001-e8f2-537e-4f6c-d104768a1214"
FORE_SVC  = "19b20000-e8f2-537e-4f6c-d104768a1214"
FORE_CHR  = "19b20001-e8f2-537e-4f6c-d104768a1214"

UPPER_NAME = "NanoArm-Upper"
FORE_NAME  = "NanoArm-Forearm"

PACKET_FMT = "<I4f"               # uint32 millis + qw, qx, qy, qz
PACKET_LEN = struct.calcsize(PACKET_FMT)  # 20 bytes
assert PACKET_LEN == 20, "packet format must be 20 bytes"

ALIGN_TOLERANCE_MS = 20.0
RING_LEN           = 100          # ~2 seconds at 50 Hz
BACKOFF_CAP_S      = 8.0
SCAN_TIMEOUT_S     = 15.0

log = logging.getLogger("ble_receiver")


@dataclass
class QuatSample:
    ts_host_ms: float     # monotonic host receive time (ms)
    ts_dev_ms:  int       # Arduino millis() timestamp
    q: np.ndarray         # (4,) Hamilton [w, x, y, z], normalized


class _SensorStream:
    """Manages one BLE connection to one Arduino. Owns a ring buffer."""

    def __init__(self, name: str, svc_uuid: str, chr_uuid: str):
        self.name = name
        self.svc  = svc_uuid
        self.chr  = chr_uuid
        self.ring: Deque[QuatSample] = deque(maxlen=RING_LEN)
        self._client: Optional[BleakClient] = None
        self._running = False
        self._connected_event = asyncio.Event()

    def is_connected(self) -> bool:
        return self._client is not None and self._client.is_connected

    async def wait_connected(self, timeout: float = 120.0) -> None:
        await asyncio.wait_for(self._connected_event.wait(), timeout=timeout)

    async def _scan_device(self) -> Optional[BLEDevice]:
        log.info(f"[{self.name}] scanning ...")
        target_uuid = self.svc.lower()
        found: dict[str, BLEDevice] = {}

        def _cb(device: BLEDevice, adv: AdvertisementData):
            uuids = [str(u).lower() for u in (adv.service_uuids or [])]
            if target_uuid in uuids or (device.name == self.name):
                found.setdefault(device.address, device)

        async with BleakScanner(detection_callback=_cb):
            await asyncio.sleep(SCAN_TIMEOUT_S)

        if not found:
            log.warning(f"[{self.name}] not found in scan")
            return None
        dev = next(iter(found.values()))
        log.info(f"[{self.name}] found {dev.name} [{dev.address}]")
        return dev

    def _on_notify(self, _sender, data: bytearray) -> None:
        if len(data) < PACKET_LEN:
            return
        ts_dev, qw, qx, qy, qz = struct.unpack_from(PACKET_FMT, data, 0)
        q = np.array([qw, qx, qy, qz], dtype=np.float64)
        n = np.linalg.norm(q)
        if n < 1e-6:
            return
        q /= n
        self.ring.append(QuatSample(
            ts_host_ms = time.monotonic() * 1000.0,
            ts_dev_ms  = int(ts_dev),
            q          = q,
        ))

    async def run_forever(self) -> None:
        """Scan, connect, subscribe. On disconnect, back off and retry."""
        self._running = True
        backoff = 1.0
        while self._running:
            device: Optional[BLEDevice] = None
            while device is None and self._running:
                device = await self._scan_device()
                if device is None:
                    log.info(f"[{self.name}] retry scan in {backoff:.0f}s")
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, BACKOFF_CAP_S)
            if not self._running:
                return

            try:
                async with BleakClient(device, timeout=15.0) as client:
                    self._client = client
                    log.info(f"[{self.name}] connected (MTU={client.mtu_size})")
                    await client.start_notify(self.chr, self._on_notify)
                    log.info(f"[{self.name}] subscribed")
                    self._connected_event.set()
                    backoff = 1.0     # reset backoff on good connection
                    while client.is_connected and self._running:
                        await asyncio.sleep(0.25)
                    log.warning(f"[{self.name}] disconnected")
            except Exception as e:
                log.error(f"[{self.name}] error: {e}")
            finally:
                self._client = None
                self._connected_event.clear()

            if self._running:
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, BACKOFF_CAP_S)

    def stop(self) -> None:
        self._running = False


class BLEReceiver:
    """Orchestrates two sensor streams; yields aligned (q_upper, q_lower) pairs."""

    def __init__(self):
        self.upper = _SensorStream(UPPER_NAME, UPPER_SVC, UPPER_CHR)
        self.fore  = _SensorStream(FORE_NAME,  FORE_SVC,  FORE_CHR)
        self._task_u: Optional[asyncio.Task] = None
        self._task_f: Optional[asyncio.Task] = None
        self._last_emitted_host_ms: float = 0.0

    async def start(self) -> None:
        self._task_u = asyncio.create_task(self.upper.run_forever())
        self._task_f = asyncio.create_task(self.fore.run_forever())
        await asyncio.gather(
            self.upper.wait_connected(timeout=120.0),
            self.fore.wait_connected(timeout=120.0),
        )

    async def stop(self) -> None:
        self.upper.stop()
        self.fore.stop()
        for t in (self._task_u, self._task_f):
            if t:
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass

    def _align_nearest(self) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
        """Match newest upper sample to nearest forearm sample by host time."""
        if not self.upper.ring or not self.fore.ring:
            return None
        u = self.upper.ring[-1]
        best, best_dt = None, float("inf")
        for s in self.fore.ring:
            dt = abs(s.ts_host_ms - u.ts_host_ms)
            if dt < best_dt:
                best, best_dt = s, dt
        if best is None or best_dt > ALIGN_TOLERANCE_MS:
            return None
        if u.ts_host_ms <= self._last_emitted_host_ms:
            return None       # don't emit the same upper-arm sample twice
        self._last_emitted_host_ms = u.ts_host_ms
        return u.ts_host_ms, u.q, best.q

    async def stream_aligned(self, rate_hz: float = 50.0) \
            -> AsyncIterator[Tuple[float, np.ndarray, np.ndarray]]:
        """Yield (ts_host_ms, q_upper, q_forearm) at approximately `rate_hz`."""
        period = 1.0 / rate_hz
        while True:
            pair = self._align_nearest()
            if pair is not None:
                yield pair
            await asyncio.sleep(period)


# ---------------------------------------------------------------------------
# standalone demo
# ---------------------------------------------------------------------------
async def _demo():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    rx = BLEReceiver()
    await rx.start()
    print("streaming aligned samples (Ctrl+C to stop) ...")
    cnt = 0
    try:
        async for ts, qu, ql in rx.stream_aligned(rate_hz=20):
            cnt += 1
            if cnt % 20 == 0:
                print(f"t={ts:.1f}ms  q_u={qu.round(3)}  q_l={ql.round(3)}")
    except KeyboardInterrupt:
        pass
    finally:
        await rx.stop()


if __name__ == "__main__":
    try:
        asyncio.run(_demo())
    except KeyboardInterrupt:
        pass